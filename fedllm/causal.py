"""Completion-only SFT and on-policy, prompt-local REINFORCE for Qwen intent generation."""

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import TensorDataset
from transformers import AutoModelForCausalLM

from .data import MODEL_REVISIONS, benchmark_tokenizer, manifest_digest

INSTRUCTION = "Identify the intent of the user's request. Reply only with the short intent name."
PROMPT_WIDTH = {"banking77": 160, "clinc150": 96}
RANK = 8


class RoutingCodec:
    """Left-pad the chat prompt. Every answer includes an explicit end token."""

    def __init__(self, model_id, task, labels, *, instruction=INSTRUCTION):
        self.tokenizer = benchmark_tokenizer(model_id)
        self.tokenizer.padding_side = "left"
        self.width = PROMPT_WIDTH[task]
        self.pad = self.tokenizer.pad_token_id
        self.eos = self.tokenizer.eos_token_id
        names = [name.casefold().replace("_", " ").rstrip("?") for name in labels]
        sequences = [self.tokenizer.encode(name, add_special_tokens=False) + [self.eos] for name in names]
        if (len(set(map(tuple, sequences))) != len(labels) or self.eos == self.pad
                or any(len(s) < 2 or self.eos in s[:-1] or self.pad in s for s in sequences)):
            raise ValueError("Routing answers must be unique complete token sequences")
        length = max(map(len, sequences))
        self.answers = torch.tensor([s + [self.pad] * (length - len(s)) for s in sequences])
        self.spec = {"task": task, "model": model_id, "model_revision": MODEL_REVISIONS[model_id],
                     "labels": labels, "instruction": instruction, "prompt_width": self.width,
                     "answer_tokens": self.answers.tolist(), "rank": RANK,
                     "template_sha256": manifest_digest(self.tokenizer.chat_template)}

    def encode(self, rows):
        dialogs = [[{"role": "system", "content": self.spec["instruction"]}, {"role": "user", "content": row["text"]}]
                   for row in rows]
        batch = self.tokenizer.apply_chat_template(
            dialogs, add_generation_prompt=True, tokenize=True, padding="max_length",
            max_length=self.width, truncation=False, return_dict=True,
        )
        if any(len(ids) != self.width for ids in batch["input_ids"]):
            raise ValueError("Prompt width would truncate a request")
        labels = torch.tensor([row["label"] for row in rows])
        if (labels < 0).any() or (labels >= len(self.answers)).any():
            raise ValueError("Unknown intent")
        return TensorDataset(torch.tensor(batch["input_ids"]), torch.tensor(batch["attention_mask"]),
                             self.answers[labels], labels)


def build_generator(model_id, device):
    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=MODEL_REVISIONS[model_id], use_safetensors=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, use_cache=False,
    )
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=RANK, lora_alpha=2 * RANK, lora_dropout=0,
        target_modules=["q_proj", "v_proj"], bias="none",
    )).to(device)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if ".lora_" not in name:
                raise ValueError(f"Unexpected trainable parameter {name}")
            parameter.data = parameter.data.float()
    # Deterministic layers during both rollout and policy scoring. Gradients stay enabled.
    return model.eval()


def position_ids(mask):
    return (mask.cumsum(-1) - 1).clamp_min(0)


def response_logprobs(model, prompt, mask, answers, active):
    """Score assistant tokens only, including the first EOS. Never train on user text."""
    length = answers.shape[1]
    all_ids = torch.cat((prompt, answers[:, :-1]), 1)
    all_mask = torch.cat((mask, active[:, :-1]), 1)
    with torch.autocast(prompt.device.type, dtype=torch.bfloat16, enabled=prompt.is_cuda):
        outputs = model(input_ids=all_ids, attention_mask=all_mask, position_ids=position_ids(all_mask),
                        logits_to_keep=length, use_cache=False)
    logits = outputs.logits.float()
    losses = F.cross_entropy(logits.flatten(0, 1), answers.flatten(), reduction="none")
    return -losses.view_as(answers).masked_fill(~active.bool(), 0)


def supervised_losses(model, prompt, mask, answers, pad):
    active = answers.ne(pad)
    return -response_logprobs(model, prompt, mask, answers, active).sum(1) / active.sum(1)


class IntentTrie:
    """Optional inference constraint built once from the entire public vocabulary."""

    def __init__(self, answers, eos, pad, device):
        edges = [{}]
        for row in answers.tolist():
            index = 0
            for token in row:
                if token == pad:
                    raise ValueError("Padding before EOS")
                if token == eos:
                    edges[index][token] = 0
                    break
                if token not in edges[index]:
                    edges[index][token] = len(edges)
                    edges.append({})
                index = edges[index][token]
            else:
                raise ValueError("Missing EOS")
        width = max(map(len, edges))
        ids = torch.zeros(len(edges), width, dtype=torch.long)
        child = torch.zeros_like(ids)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for index, options in enumerate(edges):
            for j, (token, target) in enumerate(sorted(options.items())):
                ids[index, j], child[index, j], valid[index, j] = token, target, True
        self.ids, self.child, self.valid = ids.to(device), child.to(device), valid.to(device)

    def greedy(self, logits, state):
        ids = self.ids[state]
        scores = logits.gather(1, ids).masked_fill(~self.valid[state], -torch.inf)
        index = scores.argmax(1, keepdim=True)
        return ids.gather(1, index).flatten(), self.child[state].gather(1, index).flatten()


@torch.no_grad()
def decode(model, prompt, mask, width, eos, pad, *, generator=None, trie=None, samples=1):
    """Greedy or full-softmax sampled decoding. No shortlist or target-conditioned stopping."""
    cache = None
    ids = prompt
    if generator is not None and trie is not None:
        raise ValueError("The policy loss uses full-vocabulary sampling")
    if samples < 1 or (samples != 1 and generator is None):
        raise ValueError("Shared prompt prefill requires sampled trajectories")
    state = torch.zeros(len(prompt) * samples, device=prompt.device, dtype=torch.long)
    done = torch.zeros_like(state, dtype=torch.bool)
    tokens, active = [], []
    for step in range(width):
        with torch.autocast(prompt.device.type, dtype=torch.bfloat16, enabled=prompt.is_cuda):
            outputs = model(input_ids=ids, attention_mask=mask, position_ids=position_ids(mask)[:, -ids.size(1):],
                            use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = outputs.past_key_values
        logits = outputs.logits[:, -1].float()
        if step == 0 and samples > 1:
            # Independent draws from each prompt's distribution share one prefill.
            # Keep trajectories for each prompt adjacent through scoring and clipping.
            parent = torch.arange(len(prompt), device=prompt.device).repeat_interleave(samples)
            cache.reorder_cache(parent)
            logits = logits.index_select(0, parent)
            mask = mask.index_select(0, parent)
        if trie is not None:
            choice, state = trie.greedy(logits, state)
        elif generator is None:
            choice = logits.argmax(1)
        else:
            choice = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(1)
        active.append(~done)
        choice = choice.masked_fill(done, pad)
        tokens.append(choice)
        ids = choice[:, None]
        mask = torch.cat((mask, (~done)[:, None]), 1)
        done = done | choice.eq(eos)
    return torch.stack(tokens, 1), torch.stack(active, 1)


def rloo_advantages(rewards):
    count = rewards.shape[1]
    if count < 2:
        raise ValueError("Leave-one-out requires at least two responses per prompt")
    return (rewards - (rewards.sum(1, keepdim=True) - rewards) / (count - 1)).detach()


def policy_losses(model, prompt, mask, answers, eos, pad, generator, samples=4):
    if generator is None or samples < 2:
        raise ValueError("RL requires on-policy sampling and a prompt-local baseline")
    actions = decode(model, prompt.repeat_interleave(samples, 0), mask.repeat_interleave(samples, 0),
                     answers.shape[1], eos, pad, generator=generator)
    return trajectory_losses(model, prompt, mask, answers, actions, samples)


def trajectory_losses(model, prompt, mask, answers, actions, samples):
    """Score fixed on-policy draws from the current step without any cross-prompt baseline."""
    count, width = answers.shape
    tokens, active = actions
    if tokens.shape != (count * samples, width) or active.shape != tokens.shape or samples < 2:
        raise ValueError("Expected a fixed block of trajectories per prompt")
    # The entire sampled sequence, through the first EOS, is one action.
    exact = tokens.view(count, samples, width).eq(answers[:, None, :]).all(-1).float()
    advantages = rloo_advantages(exact)
    scores = response_logprobs(model, prompt.repeat_interleave(samples, 0), mask.repeat_interleave(samples, 0),
                               tokens, active).sum(1).view(count, samples)
    return -(advantages * scores).mean(1)


def intent_ids(tokens, answers):
    match = tokens[:, None, :].eq(answers[None, :, :]).all(-1)
    return match.long().argmax(1).masked_fill(~match.any(1), len(answers))


def routing_scores(labels, predictions, classes, counts=None):
    """Last column is invalid. It adds false negatives and never an extra macro class."""
    if (labels.shape != predictions.shape or labels.ndim != 1 or not len(labels)
            or (labels < 0).any() or (labels >= classes).any()
            or (predictions < 0).any() or (predictions > classes).any()):
        raise ValueError("Invalid routing prediction vector")
    table = torch.bincount(labels * (classes + 1) + predictions,
                           minlength=classes * (classes + 1)).view(classes, classes + 1).double()
    support = table.sum(1)
    if (support == 0).any():
        raise ValueError("Missing validation labels")
    if counts is not None:
        weights = torch.as_tensor(counts, dtype=torch.float64)
        if weights.shape != support.shape or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Invalid site histogram")
        table = table / support[:, None] * weights[:, None]
        support = weights
    correct = table.diagonal()
    kept = support > 0
    denom = support + table[:, :classes].sum(0)
    return {"macro_f1": (2 * correct[kept] / denom[kept]).mean().item(),
            "accuracy": (correct.sum() / support.sum()).item(),
            "validity": 1 - (table[:, -1].sum() / support.sum()).item()}


@torch.no_grad()
def predict(model, codec, dataset, device, batch_size=32, *, constrained=False):
    answer_ids = codec.answers.to(device)
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device) if constrained else None
    predictions = []
    for batch in torch.arange(len(dataset)).split(batch_size):
        ids, mask, _, _ = dataset[batch]
        tokens, _ = decode(model, ids.to(device), mask.to(device), answer_ids.shape[1], codec.eos, codec.pad,
                           trie=trie)
        predictions.append(intent_ids(tokens, answer_ids).cpu())
    predicted = torch.cat(predictions)
    if constrained and (predicted == len(answer_ids)).any():
        raise ValueError("Decoder produced an invalid intent despite its prefix constraint")
    return predicted

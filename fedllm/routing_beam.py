"""Inference-only comparison of greedy routing with bounded beam search over public intent names."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from .causal import IntentTrie, intent_ids, position_ids
from .data import MODEL_ID, manifest_digest
from .idle_run import check_devices
from .one_time import adapter_digest
from .routing_data import TASKS, write_json
from .routing_eval import Evaluation, score_predictions
from .routing_plan import LARGE, REFERENCE_AUDITS, find_trial
from .routing_robustness import support_subset
from .routing_shift import load_pairs, paired_scores
from .routing_verify import verify_evidence


@torch.no_grad()
def beam_decode(model, prompt, mask, answers, trie, eos, pad, *, beams=4, runner_up=False):
    """Rank valid token paths by unnormalized sequence log probability including EOS.

    Scores use the full-vocabulary softmax. Restrict candidate tokens only after
    normalization. A completed answer stays in the beam with frozen score.
    The optional runner-up is the next surviving candidate, not an exhaustive search.
    """
    if not 1 <= beams <= len(answers) or (runner_up and beams < 2):
        raise ValueError("Invalid beam width")
    batch, steps = len(prompt), answers.shape[1]
    device = prompt.device
    cache, ids = None, prompt
    state = torch.zeros(batch, dtype=torch.long, device=device)
    done = torch.zeros_like(state, dtype=torch.bool)
    scores = torch.zeros(batch, device=device)
    paths = torch.full((batch, steps), pad, dtype=torch.long, device=device)
    parents_per_prompt = 1
    options = trie.ids.size(1)
    for step in range(steps):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=prompt.is_cuda):
            output = model(input_ids=ids, attention_mask=mask, position_ids=position_ids(mask)[:, -ids.size(1):],
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        logits = output.logits[:, -1].float()
        allowed = trie.ids[state]
        increments = logits.gather(1, allowed) - logits.logsumexp(dim=1, keepdim=True)
        increments.masked_fill_(~trie.valid[state] | done[:, None], -torch.inf)
        increments[:, 0] = torch.where(done, 0., increments[:, 0])
        candidates = (scores[:, None] + increments).view(batch, -1)
        count = min(beams, candidates.size(1))
        if count == 1:
            # Reproduce greedy argmax's first-index rule even for tied BF16 logits.
            scores, positions = candidates.max(dim=1, keepdim=True)
        else:
            scores, positions = candidates.topk(count, dim=1)
        offsets = torch.arange(batch, device=device)[:, None] * parents_per_prompt
        parent = (positions // options + offsets).flatten()
        column = (positions % options).flatten()
        previous_done = done[parent]
        token = allowed[parent, column].masked_fill(previous_done, pad)
        state = trie.child[state[parent], column]
        done = previous_done | token.eq(eos)
        paths = paths.index_select(0, parent)
        paths[:, step] = token
        scores = scores.flatten()
        parents_per_prompt = count
        if step != steps - 1:
            cache.reorder_cache(parent)
            ids = token[:, None]
            mask = torch.cat((mask.index_select(0, parent), (~previous_done)[:, None]), dim=1)
    best = torch.arange(batch, device=device) * parents_per_prompt
    predicted = intent_ids(paths[best], answers)
    if (predicted == len(answers)).any() or not scores[best].isfinite().all():
        raise ValueError("Search failed to return a complete valid intent")
    if runner_up:
        second = intent_ids(paths[best + 1], answers)
        alternate = scores[best + 1]
        if (not alternate.isfinite().all() or (second == len(answers)).any()
                or second.eq(predicted).any() or (alternate > scores[best]).any()):
            raise ValueError("Expected two distinct finite ranked candidates")
        return predicted, scores[best], second, alternate
    return predicted, scores[best]


def infer(evaluator, dataset, beams):
    codec, device = evaluator.codec, evaluator.device
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device)
    answers = codec.answers.to(device)
    predictions = []
    for batch in torch.arange(len(dataset)).split(32):
        prompts, mask, _, _ = dataset[batch]
        values, _ = beam_decode(evaluator.model, prompts.to(device), mask.to(device), answers, trie,
                                codec.eos, codec.pad, beams=beams)
        predictions.append(values.cpu())
    return torch.cat(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--run-id", default="public")
    parser.add_argument("--size", choices=("0.5B", "1.5B"), default="0.5B")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--check-greedy", action="store_true")
    args = parser.parse_args()
    gpu = check_devices(1)
    root = args.root
    source = root / "data" / args.task / "reference"
    variant = f"{args.task}-{args.size}"
    model = MODEL_ID if args.size == "0.5B" else LARGE
    evaluator = Evaluation(source, args.task, model, root / "warm" / variant, torch.device("cuda", 0))
    if manifest_digest(evaluator.audit) != REFERENCE_AUDITS[args.task]:
        raise ValueError("Unexpected reference split")
    native = evaluator.audit
    if args.run_id == "public":
        folder = root / "baseline" / variant
        digest = evaluator.public["adapter_sha256"]
    else:
        folder = root / "campaign" / args.run_id
        trial, plan = find_trial(root / "campaign", args.run_id)
        if trial["warm"] != variant:
            raise ValueError("Unexpected checkpoint identity")
        native = json.loads((source.parent / trial["kind"] / "audit.json").read_text())
        if (manifest_digest(native) != trial["partition_audit_sha256"]
                or native["public_sha256"] != evaluator.audit["public_sha256"]):
            raise ValueError("Unmatched validation splits")
        proof, _ = verify_evidence(folder, trial, plan, native)
        state = load_file(folder / "node-0/adapter/adapter_model.safetensors")
        digest = adapter_digest(state)
        if proof["adapter_sha256"] != digest:
            raise ValueError("Federated model checksum changed")
        evaluator.install(state)
    receipt = json.loads((folder / "verified.json").read_text())
    if receipt.get("public_adapter_sha256", receipt.get("adapter_sha256")) != digest:
        raise ValueError("Unverified inference source")
    if args.check_greedy:
        predicted = infer(evaluator, evaluator.validation, 1)
        if manifest_digest(predicted.tolist()) != receipt["scores"]["constrained"]["prediction_sha256"]:
            raise ValueError("Width one must reproduce constrained greedy generation")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    predicted = infer(evaluator, evaluator.validation, args.beams)
    elapsed = perf_counter() - started
    labels = evaluator.validation.tensors[-1]
    report = {"task": args.task, "variant": variant, "adapter_sha256": digest, "gpu_uuids": gpu,
              "run_id": args.run_id, "seconds": elapsed, "peak_bytes": torch.cuda.max_memory_allocated(),
              "beams": args.beams, "checked_greedy": args.check_greedy,
              "validation": score_predictions(labels, predicted, evaluator.audit, native)}
    if args.task == "banking77":
        names = evaluator.benchmark["label_names"]
        report["support_subset"] = support_subset(labels, predicted, names)
        if args.fixture:
            pairs = load_pairs(args.fixture, names, source)
            datasets = {lang: evaluator.codec.encode(values) for lang, values in pairs.items()}
            guesses = {lang: infer(evaluator, data, args.beams) for lang, data in datasets.items()}
            report["language"] = paired_scores(datasets["en"].tensors[-1], guesses, names)
    output = root / "beam" / f"{variant}-{args.run_id}-k{args.beams}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "predictions.json", predicted.tolist())
    write_json(output / "verified.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

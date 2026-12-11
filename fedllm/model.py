"""PEFT model construction, local training, and public holdout evaluation."""

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    Qwen2Config,
    Qwen2ForSequenceClassification,
)

from .data import MODEL_ID, MODEL_REVISIONS
from .metrics import classification_scores

DEFAULT_LORA_RANK = 8


def build_model(task, data, device, *, lora_rank=DEFAULT_LORA_RANK, freeze_lora_a=False, model_id=MODEL_ID):
    label_options = {
        "pad_token_id": data.pad_token_id,
        "id2label": dict(enumerate(data.label_names)),
        "label2id": {name: index for index, name in enumerate(data.label_names)},
        "num_labels": len(data.label_names),
        "use_cache": False,
    }
    if task == "synthetic":
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            **label_options,
        )
        base = Qwen2ForSequenceClassification(config)
    else:
        base = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            revision=MODEL_REVISIONS[model_id],
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            use_safetensors=True,
            **label_options,
        )
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_rank,
            lora_alpha=2 * lora_rank,
            target_modules=["q_proj", "v_proj"],
            modules_to_save=["score"],
        ),
    ).to(device)
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()
            if freeze_lora_a and ".lora_A." in name:
                param.requires_grad_(False)
    return model


def logits(model, ids, mask, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()


def train_round(model, params, train, args, device, sampler, noise_rng, privacy, *, clip_only=False):
    model.train()
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    count_clipping = clip_only and privacy is None
    clipped_examples = torch.zeros((), dtype=torch.int32, device=device) if count_clipping else None

    for _ in range(args.local_steps):
        indices = sampler.sample(range(len(train)), args.batch_size)
        if privacy is None and not clip_only:
            optimizer.zero_grad(set_to_none=True)
            ids, mask, labels = train[indices]
            F.cross_entropy(logits(model, ids, mask, device), labels.to(device)).backward()
        else:
            clip = args.clip if privacy is None else privacy.clip
            sums = [torch.zeros_like(param) for param in params]
            for index in indices:
                optimizer.zero_grad(set_to_none=True)
                ids, mask, label = train[index : index + 1]
                F.cross_entropy(logits(model, ids, mask, device), label.to(device)).backward()
                for param in params:
                    param.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                norm = torch.nn.utils.clip_grad_norm_(params, clip)
                if clipped_examples is not None:
                    clipped_examples.add_(norm > clip)
                for total, param in zip(sums, params, strict=True):
                    total.add_(param.grad)

            for total, param in zip(sums, params, strict=True):
                if privacy is not None:
                    # Under replace-one adjacency the clipped sum has sensitivity 2C.
                    noise = torch.randn(
                        total.shape, generator=noise_rng, device=device, dtype=total.dtype
                    )
                    total.add_(noise, alpha=privacy.noise_stddev)
                param.grad = total.div_(args.batch_size)
        optimizer.step()
        if privacy is not None:
            privacy.steps += 1
    if clipped_examples is not None:
        return {"clipped_examples": clipped_examples.item(),
                "processed_examples": args.local_steps * args.batch_size}


@torch.no_grad()
def confusion_matrix(model, test, num_labels, device, batch_size, limit, seed):
    model.eval()
    indices = torch.arange(len(test))
    if limit is not None and limit < len(test):
        indices = torch.randperm(len(test), generator=torch.Generator().manual_seed(seed))[:limit]
    confusion = torch.zeros(num_labels, num_labels, dtype=torch.int64)
    for batch in indices.split(batch_size):
        ids, mask, target = test[batch]
        predicted = logits(model, ids, mask, device).argmax(dim=-1).cpu()
        confusion += torch.bincount(
            target * num_labels + predicted, minlength=num_labels**2
        ).view_as(confusion)
    return confusion


def evaluate(model, test, num_labels, device, batch_size, limit, seed):
    return classification_scores(confusion_matrix(model, test, num_labels, device, batch_size, limit, seed))

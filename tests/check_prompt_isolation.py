"""Check prompt isolation, clipping and RLOO reward diversity on public validation examples."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from fedllm.causal import decode, policy_losses, supervised_losses
from fedllm.data import MODEL_ID
from fedllm.idle_run import check_devices
from fedllm.prompt_dp import PromptGradients, clip_and_sum, trainable_linears
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_eval import Evaluation
from fedllm.routing_plan import LARGE


def check_gradient(evaluator, batch, replacement, trajectories=None):
    model, codec = evaluator.model, evaluator.codec
    layers = trainable_linears(model)
    count = len(batch[0])

    def losses(records):
        if trajectories is None:
            return supervised_losses(model, *records, codec.pad)
        with patch("fedllm.causal.decode", return_value=trajectories):
            return policy_losses(model, *records, codec.eos, codec.pad, torch.Generator())

    def batched(records):
        model.zero_grad(set_to_none=True)
        with PromptGradients(layers, count) as collector:
            losses(records).sum().backward()
        return collector.records()

    captured = batched(batch)
    values = losses(batch)
    explicit = []
    for i in range(count):
        gradients = torch.autograd.grad(values[i], [layer.weight for layer in layers], retain_graph=i < count-1)
        explicit.append(torch.cat([part.flatten() for part in gradients]))
    expected = torch.stack(explicit)
    active = expected.norm(dim=1) > 1e-8
    similarity = torch.nn.functional.cosine_similarity(captured[active], expected[active], dim=1)
    if not len(similarity) or not similarity.isfinite().all() or similarity.min() < .995:
        raise ValueError("Gradient direction differs from individual loss derivatives")
    changed = batched(tuple(torch.cat((other[:1], value[1:])) for value, other in zip(batch, replacement, strict=True)))
    # Fixed trajectories make this a direct check of cross-record effects, with no resampling noise.
    torch.testing.assert_close(captured[1:], changed[1:], rtol=1e-5, atol=1e-6)
    if not torch.isfinite(captured).all() or not torch.isfinite(changed).all():
        raise ValueError("Non-finite gradient")
    largest = max(float(clip_and_sum(row[None], 1.).norm()) for row in captured)
    change = float((clip_and_sum(captured, 1.) - clip_and_sum(changed, 1.)).norm())
    if largest > 1.00001 or change > 2.00001:
        raise ValueError("Observed a clipping or replacement sensitivity violation")
    return {"min_nonzero_cosine": float(similarity.min()), "max_clipped_norm": largest,
            "replacement_l2": change, "unchanged_rows_max_abs": float((changed[1:] - captured[1:]).abs().max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    physical = check_devices(1)
    variant = f"{args.task}-{args.size}"
    evaluator = Evaluation(args.root / "data" / args.task / "reference", args.task,
                           MODEL_ID if args.size == "0.5B" else LARGE, args.root / "warm" / variant, device)
    public = evaluator.validation
    codec = evaluator.codec
    indices = torch.randperm(len(public), generator=torch.Generator().manual_seed(101))[:128]
    generator = torch.Generator(device=device).manual_seed(103)
    histogram = torch.zeros(5, dtype=torch.int64)
    checks = None
    for block in indices.split(4):
        batch = tuple(x.to(device) for x in public[block][:3])
        ids, mask, gold = batch
        samples = decode(evaluator.model, ids.repeat_interleave(4, 0), mask.repeat_interleave(4, 0),
                         gold.size(1), codec.eos, codec.pad, generator=generator)
        rewards = samples[0].view(len(block), 4, -1).eq(gold[:, None, :]).all(2)
        histogram += torch.bincount(rewards.sum(1).cpu(), minlength=5)
        if checks is None and ((rewards.sum(1) > 0) & (rewards.sum(1) < 4)).any():
            # Put a nonzero-advantage record first so that replacement is informative.
            selected = int(((rewards.sum(1) > 0) & (rewards.sum(1) < 4)).nonzero()[0])
            order = torch.arange(len(block), device=device).roll(-selected)
            reordered = tuple(t[order] for t in batch)
            actions = tuple(t.reshape(len(block), 4, -1)[order].reshape_as(t) for t in samples)
            replacement = tuple(t[1:2] for t in reordered)
            checks = {"sft": check_gradient(evaluator, reordered, replacement),
                      "rloo": check_gradient(evaluator, reordered, replacement, actions)}
    if checks is None:
        raise ValueError("No prompt had mixed rollout rewards")
    results = {"public_validation_only": True, "variant": variant, "gpu": physical, "checks": checks,
               "correct_among_four_histogram": histogram.tolist(), "mixed_prompts": int(histogram[1:4].sum())}
    directory = args.root / "isolation"
    directory.mkdir(exist_ok=True)
    write_json(directory / f"{variant}.json", results)
    print(json.dumps(results))


if __name__ == "__main__":
    main()

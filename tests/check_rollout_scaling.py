"""Profile equal prompt work on the public calibration split. No private training data or model release."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from fedllm.causal import decode
from fedllm.data import MODEL_ID, manifest_digest, read_records
from fedllm.idle_run import check_devices
from fedllm.privacy import PrivacyLedger
from fedllm.prompt_dp import AdapterSpace, private_step, trainable_linears
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_eval import Evaluation
from fedllm.routing_plan import LARGE, REFERENCE_AUDITS, find_trial


@torch.no_grad()
def independence(evaluator, public):
    """Compare shared and naive prefill, then replace a prompt while holding draws fixed."""
    model, codec, device = evaluator.model, evaluator.codec, evaluator.device
    ids, mask, targets = [x[:32].to(device) for x in public.tensors[:3]]

    def sample(values, masks, share):
        n = 1 if share else 4
        return decode(model, values.repeat_interleave(n, 0), masks.repeat_interleave(n, 0), targets.size(1),
                      codec.eos, codec.pad, generator=torch.Generator(device=device).manual_seed(301),
                      samples=4 if share else 1)

    original, alive = sample(ids, mask, False)
    shared, active = sample(ids, mask, True)
    ids[0] = ids[1]
    mask[0] = mask[1]
    changed, changed_active = sample(ids, mask, True)
    if not torch.equal(shared[4:], changed[4:]) or not torch.equal(active[4:], changed_active[4:]):
        raise ValueError("Changing one input influenced other prompts during shared generation")
    if shared.shape != original.shape or not active[:, 0].all() or not alive[:, 0].all():
        raise ValueError("Invalid trajectory grouping")
    return {"trajectories": len(original), "naive_vs_shared_differences": int((shared != original).any(1).sum()),
            "other_trajectories_checked": len(shared) - 4, "other_trajectories_changed": 0}


def profile(root, task, size):
    physical = check_devices(1)
    device = torch.device("cuda", 0)
    variant = f"{task}-{size}"
    model_id = MODEL_ID if size == "0.5B" else LARGE
    reference = root / "data" / task / "reference"
    evaluator = Evaluation(reference, task, model_id, root / "warm" / variant, device)
    audit, codec = evaluator.audit, evaluator.codec
    if manifest_digest(audit) != REFERENCE_AUDITS[task]:
        raise ValueError("Public calibration provenance mismatch")
    public = codec.encode(read_records(reference / "public/calibration.jsonl", audit["public_sha256"]["calibration"]))
    if torch.bincount(public.tensors[-1]).tolist() != [10] * len(codec.answers):
        raise ValueError("Use only the public ten-shot calibration cohort")
    run_id = f"{task}-{'scale-' if size == '1.5B' else ''}rloo-42"
    trial, _ = find_trial(root / "campaign", run_id)
    if trial["warm"] != variant or trial["public_adapter_sha256"] != evaluator.public["adapter_sha256"]:
        raise ValueError("Unexpected benchmark initialization")
    result = {"public_calibration_only": True, "variant": variant, "gpu": physical, "logical_batch": 128,
              "gradient_microbatch": 16, "independence": independence(evaluator, public)}
    model = evaluator.model
    space = AdapterSpace(trainable_linears(model))
    start = space.vector().clone()
    options = [("sft", 0), ("rloo", 0), ("rloo", 4), ("rloo", 32)]
    stats = {f"{policy}-{width}": [] for policy, width in options}

    def measure(policy, width, indices):
        space.load(start)
        optimizer = torch.optim.AdamW(space.parameters, lr=trial["lr"], weight_decay=0.)
        ledger = PrivacyLedger(len(public), 128, 1., trial["noise_multiplier"], 1e-5)
        noise = torch.Generator(device=device)
        rollouts = torch.Generator(device=device)
        noise.seed()
        rollouts.seed()
        # This controlled sample is restricted to public calibration inputs by the check above.
        with patch("random.SystemRandom.sample", return_value=indices) as sampler:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = perf_counter()
            private_step(model, space, public, optimizer, ledger, codec, policy, noise, rollouts,
                         rollout_prompts=width)
            torch.cuda.synchronize()
            elapsed = perf_counter() - before
            peak = torch.cuda.max_memory_allocated()
            sampler.assert_called_once_with(range(len(public)), 128)
        if ledger.steps != 1 or not space.vector().isfinite().all() or torch.equal(space.vector(), start):
            raise ValueError("Expected one successful optimization step")
        return {"seconds": elapsed, "peak_bytes": peak}

    for repeat in range(5):
        indices = torch.randperm(len(public), generator=torch.Generator().manual_seed(500 + repeat))[:128].tolist()
        offset = (repeat - 1) % len(options) if repeat else 0
        for policy, width in options[offset:] + options[:offset]:
            record = measure(policy, width, indices)
            key = f"{policy}-{width}"
            print(variant, "public step", repeat, key, record, flush=True)
            if repeat:
                stats[key].append(record)
    result["steps"] = {key: {"median_seconds": statistics.median(x["seconds"] for x in rows),
                             "max_bytes": max(x["peak_bytes"] for x in rows), "trials": rows}
                       for key, rows in stats.items()}
    output = root / "profile"
    output.mkdir(exist_ok=True)
    write_json(output / f"{variant}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    args = parser.parse_args()
    profile(args.root, args.task, args.size)


if __name__ == "__main__":
    main()

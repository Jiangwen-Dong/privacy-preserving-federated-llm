"""Negative control for the research matrix, using public inputs and zero data gradients only."""

import argparse
import json
import math
from pathlib import Path

import torch

from check_inference_stability import fp32_forward
from fedllm.causal import predict
from fedllm.data import manifest_digest
from fedllm.idle_run import check_devices
from fedllm.one_time import adapter_digest
from fedllm.privacy import PrivacyLedger
from fedllm.prompt_dp import AdapterSpace, set_private_gradient, trainable_linears
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_eval import score_predictions
from fedllm.routing_plan import find_trial, settings
from fedllm.routing_stress import load_reference
from fedllm.routing_train import snapshot


def simulated_average(space, trial, seed):
    """No data, sampling or backward pass. Public seeds only for a data-free diagnostic."""
    if (len(trial["sizes"]) != 3 or trial["mode"] != "chunked-ring" or trial["space"] != space.kind
            or trial["objective"] != "sft" or trial["rounds"] != 4 or trial["local_steps"] != 3
            or not 0 < trial["noise_multiplier"] < math.inf):
        raise ValueError("Unsupported control configuration")
    device = space.parameters[0].device
    rng = torch.Generator(device=device).manual_seed(seed)
    zero = torch.zeros_like(space.vector())
    for _ in range(trial["rounds"]):
        initial = space.vector()
        updates = []
        for size in trial["sizes"]:
            space.load(initial)
            mechanism = PrivacyLedger(size, trial["batch_size"], trial["clip"],
                                      trial["noise_multiplier"], trial["delta"])
            optimizer = torch.optim.AdamW(space.parameters, lr=trial["lr"], weight_decay=0.)
            for _ in range(trial["local_steps"]):
                optimizer.zero_grad(set_to_none=True)
                set_private_gradient(space.parameters, zero, mechanism, rng)
                optimizer.step()
                space.refresh()
            updates.append(space.vector() - initial)
        space.load(initial + torch.stack(updates).mean(0))
    if zero.count_nonzero() or not space.vector().isfinite().all():
        raise ValueError("Invalid zero-gradient control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--space", choices=("full", "columns"), required=True)
    parser.add_argument("--block", choices=range(4), type=int, required=True)
    args = parser.parse_args()
    gpu = check_devices(1)
    task, root = args.task, args.root
    variant = f"{task}-0.5B"
    name = f"{task}-{args.space}-{args.block}"
    output = root / "noise-control" / name
    if output.exists():
        raise ValueError("Use a fresh output location")
    arm = "columns" if args.space == "columns" else "sft"
    trial, plan = find_trial(root / "campaign", f"{task}-{arm}-42")
    if (trial["warm"] != variant or any(trial[k] != v for k, v in settings(arm).items())
            or trial["task"] != task or trial["kind"] != "reference"):
        raise ValueError("Unexpected schedule")
    evaluator, _, digest = load_reference(root, task, "0.5B", "public")
    if (trial["public_adapter_sha256"] != digest or manifest_digest(evaluator.audit) != trial["partition_audit_sha256"]
            or evaluator.audit["shard_sizes"] != trial["sizes"]):
        raise ValueError("Unmatched public starting point")
    labels = evaluator.validation.tensors[-1]
    public = json.loads((root / "baseline" / variant / "verified.json").read_text())
    if digest != public["public_adapter_sha256"]:
        raise ValueError("Changed public adapter")
    start = 202612200 + 1000 * TASKS.index(task) + 100 * int(arm == "columns") + 4 * args.block
    states, controls = {}, {}
    for seed in range(start, start + 4):
        evaluator.install(evaluator.start)
        space = AdapterSpace(trainable_linears(evaluator.model), args.space)
        initial = space.vector()
        simulated_average(space, trial, seed)
        states[seed] = snapshot(evaluator.model)
        controls[seed] = {"sha256": adapter_digest(states[seed]), "dimension": initial.numel(),
                          "displacement": (space.vector() - initial).norm().item()}
        if controls[seed]["sha256"] == digest:
            raise ValueError("No update in the noise-only control")
    if len({info["sha256"] for info in controls.values()}) != 4:
        raise ValueError("Repeated control")
    report = {"variant": variant, "space": args.space, "block": args.block, "zero_gradient": True,
              "task": task, "campaign_sha256": plan, "public_adapter_sha256": digest, "gpu_uuids": gpu,
              "matched_schedule": trial["run_id"], "controls": controls}
    vectors = {}
    for mode in ("bf16", "fp32"):
        forward = evaluator.model if mode == "bf16" else fp32_forward(evaluator.model)
        for seed, state in states.items():
            evaluator.install(state)
            pred = predict(forward, evaluator.codec, evaluator.validation, evaluator.device)
            scores = score_predictions(labels, pred, evaluator.audit, evaluator.audit)
            controls[seed][mode] = scores
            vectors[f"{seed}-{mode}"] = pred.tolist()
            print(json.dumps({"name": name, "mode": mode, "control": seed, "f1": scores["macro_f1"]}), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "predictions.json", vectors)
    write_json(output / "verified.json", report)


if __name__ == "__main__":
    main()

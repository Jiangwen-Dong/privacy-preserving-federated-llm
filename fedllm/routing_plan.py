"""Precommit a finite matrix of public simulations and budget overlapping releases together."""

import argparse
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dp_accounting import GaussianDpEvent, NeighboringRelation, SampledWithoutReplacementDpEvent
from dp_accounting.rdp import RdpAccountant

from .data import MODEL_ID, MODEL_REVISIONS, manifest_digest, read_benchmark
from .partition_audit import audit_partition
from .privacy import training_epsilon
from .release_journal import ACCOUNTANT_VERSION
from .residual_head import calibrate_noise
from .routing_data import KINDS, TASKS, write_json

DELTA = 1e-5
CAMPAIGN_CAP = 2.
LARGE = "Qwen/Qwen2.5-1.5B-Instruct"
REFERENCE_AUDITS = {
    "banking77": "40217f4f7fb841c82550dc1d2d1dd0d7a4af1603e4f9b8a70027ae7fc7241c66",
    "clinc150": "13ac684f885fd50066a9b6558ea076a4e905641caa902c3a2a073614e46a04ec",
}


def schedule():
    """Repeat IDs pair conditions. DP noise, sampling and rollouts use fresh draws."""
    for repeat in (42, 43, 44):
        for task in TASKS:
            for arm in ("sft", "rloo", "hybrid", "once", "columns", "low-lr", "stratified", "blocks"):
                yield task, arm, repeat
    for task in TASKS:
        for arm in ("volume-control", "volume", "tighter", "rloo-blocks", "rloo-stratified",
                    "scale-sft", "scale-rloo", "six"):
            yield task, arm, 42


def settings(arm):
    kind = {"volume-control": "stratified", "rloo-blocks": "blocks", "rloo-stratified": "stratified"}.get(
        arm, arm if arm in KINDS else "reference")
    policy = ("rloo" if "rloo" in arm else "hybrid" if arm == "hybrid" else "sft")
    model = LARGE if arm.startswith("scale-") else MODEL_ID
    # Adam's first coordinate step is approximately lr. Match its nominal L2 length
    # in the small-step full-B control to 384 projected vs 196608 full coordinates.
    lr = .0002 * (math.sqrt(384 / 196608) if arm == "low-lr" else 1.)
    return {"kind": kind, "objective": policy, "model": model, "model_revision": MODEL_REVISIONS[model],
            "space": "columns" if arm == "columns" else "full", "lr": lr, "batch_size": 64 if kind == "six" else 128,
            "mode": "one-time" if arm == "once" else "chunked-ring", "rollouts": 4, "delta": DELTA,
            "rounds": 4, "local_steps": 3, "clip": 1., "max_epsilon": 1. if arm == "tighter" else CAMPAIGN_CAP}


def composition(trials):
    """Assume the target record is on the smallest site in every release, even across tasks."""
    counts = Counter()
    for trial in trials:
        n, b, sigma = min(trial["sizes"]), trial["batch_size"], trial["noise_multiplier"]
        steps = trial["rounds"] * trial["local_steps"]
        if (trial["delta"] != DELTA or not 0 < b <= n or not 0 < sigma < math.inf or steps < 1):
            raise ValueError("Invalid campaign event")
        counts[n, b, sigma] += steps
    accountant = RdpAccountant(neighboring_relation=NeighboringRelation.REPLACE_ONE)
    for (n, b, sigma), steps in counts.items():
        accountant.compose(SampledWithoutReplacementDpEvent(n, b, GaussianDpEvent(sigma)), count=steps)
    return float(accountant.get_epsilon(DELTA)) if counts else 0.


def check_rollout_batches(trials):
    sizes = set()
    for trial in trials:
        width = trial.get("rollout_prompts", 0)
        if type(width) is not int or width < 0 or width > trial["batch_size"]:
            raise ValueError("Infeasible rollout batch")
        if trial["objective"] in ("rloo", "hybrid"):
            sizes.add(width)
        elif width:
            raise ValueError("Unexpected rollout setting in an SFT run")
    if len(sizes) > 1:
        raise ValueError("Use the same rollout batch for all policy steps")


def build_plan(data, warm, *, rollout_prompts=0):
    inputs = {}
    for task in TASKS:
        for kind in KINDS:
            directory = data / task / kind
            audit = audit_partition(directory, data / task / "reference")
            if audit != json.loads((directory / "audit.json").read_text()):
                raise ValueError("Partition no longer matches the prepared public data")
            if kind == "reference" and manifest_digest(audit) != REFERENCE_AUDITS[task]:
                raise ValueError("Unexpected public reference assignment")
            inputs[task, kind] = {"sizes": audit["shard_sizes"], "partition_audit_sha256": manifest_digest(audit),
                                 "benchmark_sha256": manifest_digest(read_benchmark(directory, task))}
    matrix = list(schedule())

    @lru_cache(None)
    def multiplier(size, batch, cap):
        return calibrate_noise([size], batch, 12 * len(matrix), cap, DELTA)

    trials = []
    for task, arm, repeat in matrix:
        configuration = settings(arm)
        if rollout_prompts and configuration["objective"] in ("rloo", "hybrid"):
            configuration["rollout_prompts"] = rollout_prompts
        variant = "1.5B" if configuration["model"] == LARGE else "0.5B"
        warm_name = f"{task}-{variant}"
        public = json.loads((warm / warm_name / "calibration.json").read_text())
        info = inputs[task, configuration["kind"]]
        worst = min(inputs[task, "volume"]["sizes"] if arm == "volume-control" else info["sizes"])
        sigma = multiplier(worst, configuration["batch_size"], configuration["max_epsilon"])
        trials.append({**configuration, **info, "task": task, "arm": arm, "seed": repeat,
                       "run_id": f"{task}-{arm}-{repeat}", "warm": warm_name,
                       "public_adapter_sha256": public["adapter_sha256"], "noise_multiplier": sigma})
    check_rollout_batches(trials)
    budget = composition(trials)
    if not 0 < budget <= CAMPAIGN_CAP:
        raise ValueError(f"Planned cumulative budget exceeds the cap: {budget}")
    return {"accountant_version": ACCOUNTANT_VERSION, "delta": DELTA, "cap": CAMPAIGN_CAP,
            "planned_epsilon": budget, "trials": trials}


def open_plan(root):
    plan = json.loads((root / "plan.json").read_text())
    if ((root / "plan.sha256").read_text().strip() != manifest_digest(plan)
            or plan["accountant_version"] != ACCOUNTANT_VERSION or plan["delta"] != DELTA
            or plan["cap"] != CAMPAIGN_CAP or not 0 < plan["planned_epsilon"] <= CAMPAIGN_CAP):
        raise ValueError("Campaign identity or privacy budget mismatch")
    ids = [trial["run_id"] for trial in plan["trials"]]
    if len(ids) != len(set(ids)) or not ids or any(Path(i).name != i or i in (".", "..") for i in ids):
        raise ValueError("Invalid or repeated campaign release ID")
    check_rollout_batches(plan["trials"])
    return plan


def find_trial(root, run_id):
    plan = open_plan(root)
    for trial in plan["trials"]:
        if trial["run_id"] == run_id:
            return trial, manifest_digest(plan)
    raise ValueError("Unplanned release")


def check_plan_sources(plan, data, warm):
    """Reject changed inputs, trial overrides and recalibrated budgets before a launch or audit."""
    width = max(t.get("rollout_prompts", 0) for t in plan["trials"])
    if plan != build_plan(data, warm, rollout_prompts=width):
        raise ValueError("Input identity or calibrated schedule differs from the precommitted plan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-prompts", type=int, default=0,
                        help="Opt in to shared-prefill RLOO with this many prompts per generation pass")
    args = parser.parse_args()
    plan = build_plan(args.data, args.warm, rollout_prompts=args.rollout_prompts)
    # Precharge the entire fixed schedule before training. Never reuse a claimed slot.
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "plan.json", plan)
    with (args.output / "plan.sha256").open("x") as file:
        file.write(manifest_digest(plan) + "\n")
        file.flush()
        os.fsync(file.fileno())
    print(json.dumps({**{k: v for k, v in plan.items() if k != "trials"}, "slots": len(plan["trials"]),
                      "sha256": manifest_digest(plan)}))
    for trial in plan["trials"]:
        if trial["seed"] == 42:
            bound = training_epsilon(min(trial["sizes"]), trial["batch_size"], trial["noise_multiplier"], 12, DELTA)
            print(trial["run_id"], trial["noise_multiplier"], bound)


if __name__ == "__main__":
    main()

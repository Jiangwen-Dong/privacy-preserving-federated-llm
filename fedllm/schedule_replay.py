"""Replay fixed and compute-only round ordering on synthetic site capacities."""

import argparse
import json
from pathlib import Path
from statistics import median

RESOURCES = ("gpu_seconds", "checkpoint_mib", "network_mib")


def replay(jobs, windows, policy):
    """Schedule at most one round per job per window with every required site present."""
    if not callable(policy) and policy not in ("fixed", "compute_only"):
        raise ValueError("Unknown scheduling policy")
    remaining = {job["name"]: job["rounds"] for job in jobs}
    completion = {}
    placements = []
    for start, capacity in enumerate(windows):
        available = [list(site) for site in capacity]
        ready = [job for job in jobs if job["release_window"] <= start and remaining[job["name"]] > 0]
        if policy == "compute_only":
            ready.sort(key=lambda job: max(site[0] for site in job["demand"]))
        elif callable(policy):
            ready.sort(key=lambda job: policy(start, job, remaining[job["name"]]))
        for job in ready:
            demand = job["demand"]
            if any(required > free for need, budget in zip(demand, available, strict=True)
                   for required, free in zip(need, budget, strict=True)):
                continue
            available = [[free - required for required, free in zip(need, budget, strict=True)]
                         for need, budget in zip(demand, available, strict=True)]
            name = job["name"]
            remaining[name] -= 1
            placements.append({"window": start, "job": name, "round": job["rounds"] - remaining[name]})
            if remaining[name] == 0:
                completion[name] = start + 1
    latency = [completion[job["name"]] - job["release_window"] for job in jobs if job["name"] in completion]
    return {"completed": len(completion), "total": len(jobs), "rounds_scheduled": len(placements),
            "median_completion_windows": median(latency) if latency else None,
            "completion_window": completion, "unscheduled_rounds": remaining, "placements": placements}


def synthetic_traces():
    jobs = [
        {"name": "adapter", "release_window": 0, "rounds": 4,
         "demand": [[28, 12, 12], [30, 12, 12], [29, 12, 12]]},
        {"name": "head", "release_window": 0, "rounds": 4,
         "demand": [[8, 4, 3], [10, 4, 3], [9, 4, 3]]},
        {"name": "compact_adapter", "release_window": 1, "rounds": 4,
         "demand": [[16, 8, 8], [17, 8, 8], [15, 8, 8]]},
    ]
    site = (42, 20, 22)
    capacities = {
        "balanced": [site, site, site],
        "slow_site": [site, (32, 20, 22), site],
        "limited_checkpoint": [site, site, (42, 13, 22)],
        "limited_network": [site, (42, 20, 13), site],
    }
    return jobs, {scenario: [budget] * 8 for scenario, budget in capacities.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs, scenarios = synthetic_traces()
    report = {"resources": RESOURCES, "jobs": jobs, "scenarios": {
        scenario: {"capacity_by_window": windows, **{
            policy: replay(jobs, windows, policy) for policy in ("fixed", "compute_only")
        }} for scenario, windows in scenarios.items()
    }}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as path:
        json.dump(report, path, indent=2)
        path.write("\n")


if __name__ == "__main__":
    main()

"""CPU-only quota replay from already completed public experiment profiles."""

import argparse
import gzip
import json
import math
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from fedllm.capacity import OMIT, POLICIES, lookahead, offline_bound, schedule, verify
from fedllm.data import manifest_digest
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_plan import find_trial
from fedllm.schedule_replay import synthetic_traces

ARMS = ("sft", "columns", "scale-sft", "rloo")
PRESSURE = {"balanced": (), "gpu": (0,), "checkpoint": (1,), "network": (2,), "joint": (0, 1, 2)}
TRIALS = 24


def read(path):
    return json.loads(path.read_text())


def measurements(root, task):
    profiles = []
    for arm in ARMS:
        name = f"{task}-{arm}-42"
        trial, identity = find_trial(root / "campaign", name)
        folder = root / "campaign" / name
        r = read(folder / "verified.json")
        if (r["status"] != "verified" or r["trial"] != trial or r["campaign_sha256"] != identity
                or len(trial["sizes"]) != 3 or trial["rounds"] != 4):
            raise ValueError("Use verified three-site workloads only")
        demand = []
        for i in range(3):
            site = folder / f"node-{i}"
            metrics = read(site / "metrics.json")
            config, rounds = metrics["config"], metrics["rounds"]
            path = site / "adapter/adapter_model.safetensors"
            if (config["run_id"] != name or config["node"] != i or config["campaign_sha256"] != identity
                    or sha256(path.read_bytes()).hexdigest() != r["checkpoint_sha256"][i]
                    or [x["round"] for x in rounds] != [1, 2, 3, 4]):
                raise ValueError("Incomplete workload profile")
            demand.append([math.ceil(1000*max(row["train_s"] for row in rounds)), path.stat().st_size,
                           max(row["sent_payload_bytes"] for row in rounds)])
        if sum(x[2] for x in demand) * trial["rounds"] != r["sent_payload_bytes"]:
            raise ValueError("Unexpected change to per-round tensor sizes")
        profiles.append(dict(name=arm, run_id=name, release_window=0, rounds=4, demand=demand))
    return profiles


def calendars(jobs, stressed, rng):
    sums = [[sum(job["demand"][i][axis] for job in jobs) for axis in range(3)]
            for i in range(len(jobs[0]["demand"]))]
    base = [[(n * 9 + 9) // 10 for n in row] for row in sums]
    expected, changed = ([[site.copy() for site in base] for _ in range(8)] for _ in range(2))
    for axis in stressed:
        site = rng.randrange(len(sums))
        order = list(range(8))
        rng.shuffle(order)
        quota = (sums[site][axis]*3 + 9) // 10
        for window in order[:4]:
            expected[window][site][axis] = quota
        for window in order[:3] + order[4:5]:
            changed[window][site][axis] = quota
    return expected, changed


def experiment(profiles, seed, *, planning=False):
    traces = []
    for repeat in range(2 * TRIALS if planning else TRIALS):
        rng = random.Random(seed + repeat)
        jobs = [{**job, "release_window": rng.randrange(2)} for job in profiles]
        rng.shuffle(jobs)
        jobs[0]["release_window"] = 0
        for name, axes in PRESSURE.items():
            forecast, changed = calendars(jobs, axes, rng)
            for calendar, actual in (("accurate", forecast), ("changed", changed)):
                limit = offline_bound(jobs, actual)
                results = {}
                for policy in POLICIES:
                    outcome = schedule(jobs, actual, forecast, policy)
                    pending = verify(jobs, actual, outcome)
                    if outcome["completed"] > limit:
                        raise ValueError("More completions than the exact offline limit")
                    results[policy] = {**outcome, "partial_rounds": pending}
                if planning:
                    for omit in (None, *OMIT):
                        tag = "plan" if omit is None else f"plan_{omit}"
                        outcome = lookahead(jobs, actual, forecast, ignore=omit)
                        pending = verify(jobs, actual, outcome)
                        if (outcome["completed"] > limit or
                                (not omit and calendar == "accurate" and outcome["completed"] != limit)):
                            raise ValueError("Inconsistent lookahead results")
                        results[tag] = {**outcome, "partial_rounds": pending}
                traces.append(dict(repeat=repeat, scenario=name, calendar=calendar, jobs=jobs, forecast=forecast,
                                   actual=actual, offline_limit=limit, policies=results))
    return traces


def summarize(traces):
    totals = {"jobs": sum(len(trace["jobs"]) for trace in traces),
              "offline_limit": sum(trace["offline_limit"] for trace in traces)}
    for policy in traces[0]["policies"]:
        complete = Counter(dict.fromkeys(ARMS, 0))
        common_wait = []
        partial = 0
        for trace in traces:
            outcome = trace["policies"][policy]
            finish = outcome["completion_window"]
            complete.update(finish.keys())
            partial += outcome["partial_rounds"]
            for job in trace["jobs"]:
                key = job["name"]
                if all(key in rec["completion_window"] for rec in trace["policies"].values()):
                    common_wait.append(finish[key] - job["release_window"])
        totals[policy] = dict(by_arm=dict(complete), completed=sum(complete.values()), partial_rounds=partial,
                              common=len(common_wait), median_common_windows=median(common_wait) if common_wait else None)
    return totals


def scale_check(profiles):
    """Duplicate resource profiles, never training tasks. The three original profiles repeat eight times."""
    jobs = []
    for copy in range(25):
        for p in profiles:
            jobs.append(dict(name=f"{p['name']}-{copy}", demand=p["demand"]*8, rounds=4, release_window=copy % 4))
    rng = random.Random(80)
    rng.shuffle(jobs)
    base = [[sum(job["demand"][s][d] for job in jobs)//5 for d in range(3)] for s in range(24)]
    windows = [[site.copy() for site in base] for _ in range(32)]
    for w, budgets in enumerate(windows):
        budgets[w % 24][w % 3] //= 2
    timings = []
    expected = None
    for i in range(6):
        started = perf_counter()
        result = schedule(jobs, windows, windows)
        elapsed = (perf_counter() - started)*1000
        verify(jobs, windows, result)
        if i:
            timings.append(elapsed)
            if result != expected:
                raise ValueError("Non-reproducible synthetic replay")
        expected = result
    return {"jobs": len(jobs), "sites": 24, "windows": len(windows), "median_ms": median(timings),
            "timings_ms": timings, "completed": result["completed"],
            "placements": result["rounds_scheduled"], "sha256": manifest_digest(result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lookahead", action="store_true", help="Use fresh calendars for the planning study")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    jobs, legacy = synthetic_traces()
    result = {"units": ["training_ms", "checkpoint_write_bytes", "tensor_send_bytes"], "legacy": {}, "tasks": {}}
    for name, windows in legacy.items():
        result["legacy"][name] = {p: schedule(jobs, windows, windows, p) for p in POLICIES}
        for item in result["legacy"][name].values():
            verify(jobs, windows, item)
    for i, task in enumerate(TASKS):
        profiles = measurements(args.root, task)
        seed = (20271301 if args.lookahead else 20261220) + 1000 * i
        traces = experiment(profiles, seed, planning=args.lookahead)
        with gzip.open(args.output / f"{task}.json.gz", "xt", encoding="utf-8") as stream:
            json.dump(traces, stream, allow_nan=False)
        block = {"profiles": profiles, "seed": seed, "traces": len(traces),
                 "sha256": manifest_digest(traces), "scale": scale_check(profiles)}
        for calendar in ("accurate", "changed"):
            subset = [t for t in traces if t["calendar"] == calendar]
            block[calendar] = {c: summarize([t for t in subset if t["scenario"] == c]) for c in PRESSURE}
            block[calendar]["limited"] = summarize([t for t in subset if t["scenario"] != "balanced"])
        result["tasks"][task] = block
        print(task, json.dumps(block["changed"]["limited"]))
    write_json(args.output/"summary.json", result)


if __name__ == "__main__":
    main()

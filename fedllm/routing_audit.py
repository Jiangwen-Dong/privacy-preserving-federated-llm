"""Cross-check cumulative privacy directly from the site journals of a routing campaign."""

import argparse
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from dp_accounting import GaussianDpEvent, NeighboringRelation, SampledWithoutReplacementDpEvent
from dp_accounting.rdp import RdpAccountant
from dp_accounting.rdp.rdp_privacy_accountant import compute_epsilon

from .data import manifest_digest, read_records
from .prepare import text_key
from .release_journal import read_settings
from .routing_data import TASKS, write_json
from .routing_plan import DELTA, open_plan


@lru_cache(None)
def curve(size, batch, sigma, steps):
    accountant = RdpAccountant(neighboring_relation=NeighboringRelation.REPLACE_ONE)
    accountant.compose(SampledWithoutReplacementDpEvent(size, batch, GaussianDpEvent(sigma)), count=steps)
    return np.asarray(accountant.rdp)


def envelope(curves):
    """One site can contain the changed record per slot. Take the worst site at each order."""
    if not curves or any(not group for group in curves):
        raise ValueError("Expected nonempty site groups")
    costs = np.sum([np.max(group, axis=0) for group in curves], axis=0)
    orders = RdpAccountant(neighboring_relation=NeighboringRelation.REPLACE_ONE).orders
    epsilon, order = compute_epsilon(orders, costs, DELTA)
    return {"epsilon": float(epsilon), "delta": DELTA, "optimal_order": float(order)}


def read_curve(path, trial, rank, digest):
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Corrupt journal")
        settings = read_settings(db)
        runs = db.execute("SELECT id FROM runs").fetchall()
        reservations = db.execute("SELECT run_id, round_no, through_step FROM releases ORDER BY round_no").fetchall()
    bound, mechanism = settings["binding"], settings["mechanism"]
    count = trial["rounds"] if trial["mode"] == "chunked-ring" else 1
    total_steps = trial["rounds"] * trial["local_steps"]
    expected = [(trial["run_id"], index, index * (total_steps // count)) for index in range(1, count + 1)]
    if (runs != [(trial["run_id"],)] or reservations != expected or bound["campaign"] != digest
            or bound["rank"] != rank or bound["run_id"] != trial["run_id"]
            or mechanism["dataset_size"] != trial["sizes"][rank] or mechanism["delta"] != DELTA
            or any(mechanism[k] != trial[k] for k in ("batch_size", "clip", "noise_multiplier"))):
        raise ValueError(f"Unplanned or incomplete journal {path}")
    return curve(mechanism["dataset_size"], mechanism["batch_size"], mechanism["noise_multiplier"],
                 reservations[-1][2]), len(reservations)


def cross_task_overlap(data):
    """Audit the public inputs only. Return counts, never membership or text."""
    inventories = []
    for task in TASKS:
        reference = data / task / "reference"
        groups = {"training": "node-*/train.jsonl", **{split: f"public/{split}.jsonl"
                  for split in ("validation", "calibration", "test")}}
        inventories.append({group: {text_key(row["text"]) for path in reference.glob(pattern)
                                    for row in read_records(path)} for group, pattern in groups.items()})
    a, b = inventories
    return {f"{TASKS[0]}/{x} and {TASKS[1]}/{y}": len(a[x] & b[y]) for x, y in product(a, b)}


def assignments(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"event": "gpu_assignment"')]
    if not rows or any(len(row["devices"]) != expected for row in rows):
        raise ValueError(f"Missing GPU assignment in {path}")
    for row in rows:
        if (any(index == 3 for index, _ in row["devices"])
                or len(set(uuid for _, uuid in row["devices"])) != expected):
            raise ValueError("Forbidden or repeated physical GPU")
    return rows[-1]["devices"]


def audit(root, partial=False):
    campaign = root / "campaign"
    plan = open_plan(campaign)
    identity = manifest_digest(plan)
    planned = {trial["run_id"] for trial in plan["trials"]}
    if not {path.name for path in campaign.iterdir() if path.is_dir()} <= planned:
        raise ValueError("Unplanned campaign folder")
    accounted = {task: [] for task in TASKS}
    journals = reservations = total_examples = 0
    gpu_counts = Counter()
    slots = []
    for trial in plan["trials"]:
        path = campaign / trial["run_id"]
        if partial and not (path / "verified.json").is_file():
            continue
        receipt = json.loads((path / "verified.json").read_text())
        n = len(trial["sizes"])
        if (receipt["trial"] != trial or receipt["campaign_sha256"] != identity or receipt["status"] != "verified"
                or json.loads((path / "training-exit.json").read_text())["exit_code"] != 0
                or len(list(path.glob("node-*/release.sqlite3"))) != n):
            raise ValueError(f"Invalid checkpoint or journal count at {path}")
        for logfile, uuids in (("train.log", receipt["gpu_uuids"]), ("verify.log", receipt["replay_gpu_uuids"])):
            assigned = assignments(path / logfile, n if logfile == "train.log" else 1)
            if [uuid for _, uuid in assigned] != uuids:
                raise ValueError("Physical assignment log differs from the receipt")
            gpu_counts.update(index for index, _ in assigned)
        curves = []
        for rank in range(n):
            site_curve, count = read_curve(path / f"node-{rank}/release.sqlite3", trial, rank, identity)
            curves.append(site_curve)
            journals += 1
            reservations += count
        if not math.isclose(envelope([curves])["epsilon"], receipt["privacy"]["epsilon"], rel_tol=1e-9):
            raise ValueError(f"Run privacy envelope differs at {path}")
        accounted[trial["task"]].append(curves)
        slots.append(curves)
        total_examples += n * trial["batch_size"] * trial["local_steps"] * trial["rounds"]
    combined = envelope(slots)
    if (combined["epsilon"] > plan["cap"] or (not partial and
            (not math.isclose(combined["epsilon"], plan["planned_epsilon"], rel_tol=1e-9)
             or len(slots) != len(planned)))):
        raise ValueError("Campaign privacy bound exceeds or differs from the precommitted cap")
    return {"campaign_sha256": identity, "partial": partial, "slots": len(slots), "journals": journals,
            "reservations": reservations, "sampled_prompts_with_repetitions": total_examples,
            "combined": combined, "by_task": {task: envelope(group) for task, group in accounted.items() if group},
            "worker_gpu_assignments_including_replays": dict(gpu_counts),
            "normalized_cross_task_overlap": cross_task_overlap(root / "data")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = audit(args.root, args.partial)
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

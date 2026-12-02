"""Extend the journaled CFPB development study with one 512-token head per seed."""

import argparse
import hashlib
import json
from pathlib import Path

from .data import manifest_digest, read_benchmark
from .public_head import HEAD_FILENAME
from .release_journal import ACCOUNTANT_VERSION, reconcile
from .residual_head import calibrate_noise
from .utility_study import DELTA, choose_cards, run_trial


def train(data, study, output, seed):
    data, study = data.resolve(), study.resolve()
    benchmark = read_benchmark(data, "cfpb")
    audit_path = data / "audit.json"
    audit = json.loads(audit_path.read_text())
    protocol = json.loads((study / "protocol.json").read_text())
    sigma = calibrate_noise(audit["shard_sizes"], 32, 12, 2, DELTA)
    if (ACCOUNTANT_VERSION != "0.6.0" or manifest_digest(audit) != benchmark["audit_sha256"]
            or protocol["audit_sha256"] != benchmark["audit_sha256"]
            or protocol["noise_multiplier"] != sigma or protocol["study_cumulative_cap"] != 4):
        raise ValueError("Calibration or company audit differs from the original pilot")
    reference = study / ("head-only" if seed == 42 else "paired-local/paired-head-only")
    head = study / "public-head"
    digest = hashlib.sha256((head / HEAD_FILENAME).read_bytes()).hexdigest()
    for site in range(3):
        cfg = json.loads((reference / f"node-{site}/metrics.json").read_text())["config"]
        if (cfg["seed"] != seed or cfg["max_length"] != 256 or not cfg["head_only"]
                or cfg["public_head_sha256"] != digest or cfg["partition_audit_sha256"] != benchmark["audit_sha256"]):
            raise ValueError("The reference head or company split differs before training")
    journals = study / "journals"
    expected_releases = {42: 4, 43: 5}[seed]

    def check_journals(releases):
        reports = [reconcile(journals / f"node-{i}.sqlite3") for i in range(3)]
        if any(r["charged_steps"] != releases * 12 or r["reservations"] != releases
               or r["max_epsilon"] != 4 or r["epsilon"] > 4 for r in reports):
            raise ValueError("Unexpected cumulative journal state. Inspect the original reservations.")
        return reports

    check_journals(expected_releases)
    output.mkdir(parents=True, exist_ok=True)
    name = f"head-512-seed-{seed}"
    result = run_trial(data, output, name, task="cfpb", mode="one-time", nodes=3, batch=32, steps=3,
                       lr=0.0002, sigma=sigma, seed=seed, devices=choose_cards(3),
                       public_head=head, public_head_max_length=256, max_length=512,
                       local_timing=True, head_only=True, partition_audit=audit_path, compare_local=True,
                       release_journal=journals, cumulative_cap=4)
    result["journals"] = check_journals(expected_releases + 1)
    with (output / f"{name}.json").open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43))
    args = parser.parse_args()
    train(args.data, args.study, args.output, args.seed)

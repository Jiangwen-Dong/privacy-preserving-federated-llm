"""Compare one-time and repeated fixed-A releases on public CLINC150 validation."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from .clinc_confirmation import DELTA, RECIPE, SEEDS
from .data import manifest_digest, read_benchmark
from .privacy import PrivacyLedger
from .release_journal import ACCOUNTANT_VERSION, ReleaseJournal, reconcile
from .residual_head import calibrate_noise
from .utility_study import choose_cards, run_trial


def run_study(args):
    audit = json.loads(args.audit.read_text())
    benchmark = read_benchmark(args.data, "clinc150")
    if (ACCOUNTANT_VERSION != "0.6.0" or audit["partition_seed"] != 43 or audit["alpha"] != 0.5
            or len(audit["shard_sizes"]) != 3 or sum(audit["shard_sizes"]) != 13495
            or benchmark["validation_records"] != 3000 or benchmark["shard_sizes"] != audit["shard_sizes"]):
        raise ValueError("Expected the audited CLINC150 partition 43 and dp-accounting 0.6.0")
    sigma = calibrate_noise(audit["shard_sizes"], 128, 12, 2, DELTA)
    cases = [(seed, mode) for seed in SEEDS for mode in
             (("one-time", "ring") if seed % 2 == 0 else ("ring", "one-time"))]
    protocol = {"cases": cases, "recipe": RECIPE, "fixed_a": True, "per_run_cap": 2, "delta": DELTA,
                "noise_multiplier": sigma, "partition_audit_sha256": manifest_digest(audit),
                "head_sha256": json.loads((args.head / "calibration.json").read_text())["head_sha256"],
                "study_cumulative_cap": 6, "split": "validation", "minimum_repeat_gain_points": 0.50}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    journals = args.output / "journals"
    for rank, size in enumerate(audit["shard_sizes"]):
        privacy = PrivacyLedger(size, 128, 1.0, sigma, DELTA)
        ReleaseJournal(journals / f"node-{rank}.sqlite3",
                       {"task": "clinc150", "site_rank": rank, "world_size": 3, "data": audit["shard_sha256"][rank]},
                       privacy, protocol["study_cumulative_cap"], initialize=True)

    def run_case(case, cards):
        seed, mode = case
        name = f"fixed-a-{seed}-{mode}"
        result = run_trial(args.data, args.output, name, mode=mode, nodes=3, batch=128, steps=3, lr=0.0002,
                           sigma=sigma, seed=seed, task="clinc150", public_head=args.head, partition_audit=args.audit,
                           local_timing=True, devices=cards, freeze_lora_a=True, release_journal=journals,
                           cumulative_cap=protocol["study_cumulative_cap"])
        command = [sys.executable, "-m", "fedllm.lora_evaluate", "--run-dir", str(args.output / name),
                   "--public-head", str(args.head), "--data-dir", str(args.data), "--partition-audit", str(args.audit),
                   "--split", "validation"]
        replay_card = choose_cards(1, allowed={index for index, _ in cards})[0]
        score = json.loads(subprocess.check_output(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": replay_card[1]}))
        if (score["shared"]["eval_examples"] != 3000 or result["public_head_sha256"] != protocol["head_sha256"]
                or score["training_partition_audit_sha256"] != protocol["partition_audit_sha256"]):
            raise ValueError("Validation replay provenance differs from the protocol")
        result["replay"] = score
        (args.output / f"{name}.json").write_text(json.dumps(result, indent=2))
        return result

    results = []
    while len(results) < len(cases):
        cards = choose_cards(min(args.parallel, len(cases) - len(results)) * 3, up_to=True)
        if len(cards) < 3:
            cards = choose_cards(3)
        batch = cases[len(results):len(results) + len(cards) // 3]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [pool.submit(run_case, case, cards[i * 3:(i + 1) * 3]) for i, case in enumerate(batch)]
            results.extend(future.result() for future in futures)
    ledgers = [reconcile(journals / f"node-{rank}.sqlite3") for rank in range(3)]
    if any(row["charged_steps"] != 72 or row["reservations"] != 15 for row in ledgers):
        raise ValueError("Cumulative journal differs from the six completed run schedules")
    scores = {(row["seed"], row["mode"]): row["replay"]["shared"] for row in results}
    pairs = []
    for seed in SEEDS:
        ring, once = scores[seed, "ring"], scores[seed, "one-time"]
        pairs.append({"seed": seed, "macro_f1_points": 100 * (ring["macro_f1"] - once["macro_f1"]),
                      "worst_site_points": 100 * (min(ring["site_macro_f1"]) - min(once["site_macro_f1"]))})
    summary = {"runs": results, "journals": ledgers, "ring_minus_once": pairs,
               "mean_macro_f1_difference_points": fmean(p["macro_f1_points"] for p in pairs)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "audit", "head", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parallel", type=int, choices=(1, 2, 3), default=1)
    run_study(parser.parse_args())

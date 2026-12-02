"""Run the prespecified CFPB June development check on idle RTX 3090 GPUs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .data import benchmark_tokenizer, manifest_digest, read_benchmark, read_records
from .release_journal import ACCOUNTANT_VERSION, reconcile
from .residual_head import calibrate_noise
from .utility_study import DELTA, choose_cards, run_trial


def run(data, root, *, paired_local=False):
    audit_path = data / "audit.json"
    audit = json.loads(audit_path.read_text())
    benchmark = read_benchmark(data, "cfpb")
    if manifest_digest(audit) != benchmark["audit_sha256"] or ACCOUNTANT_VERSION != "0.6.0":
        raise ValueError("Unexpected audit or DP accountant")
    head = root / "public-head"
    sigma = calibrate_noise(audit["shard_sizes"], 32, 12, 2, DELTA)
    protocol = {"split": "validation", "model_input_tokens": 256, "calibration_epochs": 5,
                "rounds": 4, "local_steps": 3, "batch": 32, "seed": 42, "clip": 1, "lr": 0.0002,
                "cases": ["head-only", "rank8"], "noise_multiplier": sigma, "delta": DELTA,
                "per_run_cap": 2, "study_cumulative_cap": 4, "audit_sha256": manifest_digest(audit)}
    journals_dir = root / "journals"
    if paired_local:
        if json.loads((root / "protocol.json").read_text()) != protocol:
            raise ValueError("Follow-up requires the same company pilot protocol")
        if any(reconcile(journals_dir / f"node-{i}.sqlite3")["charged_steps"] != 24 for i in range(3)):
            raise ValueError("Expected the original two completed releases in each study journal")
        lengths = json.loads((root / "summary.json").read_text())["training_lengths"]
        protocol = {**protocol, "seed": 43, "compare_local": True}
        root = root / "paired-local"
        root.mkdir(exist_ok=False)
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
        tokenizer = benchmark_tokenizer()
        lengths = []
        for rank, digest in enumerate(audit["shard_sha256"]):
            rows = read_records(data / f"node-{rank}/train.jsonl", digest)
            sizes = tokenizer([row["text"] for row in rows], truncation=False, return_length=True)["length"]
            lengths.append({"count": len(sizes), "exceeding": {n: sum(size > n for size in sizes) for n in (64, 256, 512)}})
        card = choose_cards(1)[0][1]
        with (root / "public-head.log").open("x") as log:
            subprocess.run([sys.executable, "-m", "fedllm.public_head", "--data-dir", str(data), "--max-length",
                            "256", "--epochs", "5", "--output", str(head)], check=True, stdout=log, stderr=log,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": card})
    results = []
    for arm in protocol["cases"]:
        name = f"paired-{arm}" if paired_local else arm
        cards = choose_cards(3)
        result = run_trial(data, root, name, task="cfpb", mode="one-time", nodes=3, batch=32, steps=3,
                           lr=0.0002, sigma=sigma, seed=protocol["seed"], devices=cards, public_head=head,
                           local_timing=True, head_only=arm == "head-only", partition_audit=audit_path,
                           release_journal=journals_dir, cumulative_cap=4, init_journal=not paired_local and arm == "head-only",
                           max_length=256, compare_local=paired_local)
        command = [sys.executable, "-m", "fedllm.lora_evaluate", "--run-dir", str(root / name),
                   "--data-dir", str(data), "--public-head", str(head), "--partition-audit", str(audit_path),
                   "--split", "validation", "--score-public-head"]
        card = choose_cards(1)[0][1]
        result["scores"] = json.loads(subprocess.check_output(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": card}))
        if paired_local:
            summaries = [json.loads((root / name / f"node-{i}/metrics.json").read_text())["summary"] for i in range(3)]
            pooled = summaries[0]["pooled_local_before_release"]
            if (any(s["pooled_local_before_release"] != pooled for s in summaries)
                    or pooled["eval_examples"] != result["scores"]["shared"]["eval_examples"]):
                raise ValueError("Local and shared evaluations disagree on the public holdout")
            result["independent_local"] = {**pooled, "site_macro_f1": [s["local_before_release"]["macro_f1"] for s in summaries]}
        (root / f"{name}.json").write_text(json.dumps(result, indent=2))
        results.append(result)
    journals = [reconcile(journals_dir / f"node-{rank}.sqlite3") for rank in range(3)]
    expected_runs = 4 if paired_local else 2
    if any(j["charged_steps"] != 12 * expected_runs or j["reservations"] != expected_runs for j in journals):
        raise ValueError("CFPB cumulative charges differ from completed releases")
    (root / "summary.json").write_text(json.dumps({"runs": results, "training_lengths": lengths,
                                                   "journals": journals}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-local", action="store_true", help="Reuse the completed pilot journal and head for the seed-43 local comparison.")
    args = parser.parse_args()
    run(args.data, args.output, paired_local=args.paired_local)

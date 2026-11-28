"""Run matched public CLINC150 clipping controls and a private ring budget sweep."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import fmean, stdev

from .data import read_benchmark
from .residual_head import calibrate_noise
from .utility_study import choose_cards, run_trial
from .verify import verify_run

SEEDS = (42, 43, 44)
CONDITIONS = {"ordinary": "--no-dp", "clipping": "--clip-only", "dp1": 1, "dp2": 2, "dp4": 4}
METRICS = ("macro_f1", "accuracy", "worst_site_macro_f1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def replay_score(args, run_dir, name, head):
    index, uuid = choose_cards(1)[0]
    print(f"Replaying {name} checkpoints on physical GPU {index}", flush=True)
    with (args.output / f"{name}.validation.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, "-m", "fedllm.lora_evaluate", "--run-dir", str(run_dir),
             "--data-dir", str(args.data_dir), "--public-head", str(head),
             "--partition-audit", str(args.partition_audit), "--split", "validation"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid}, stdout=subprocess.PIPE,
            stderr=log, text=True, check=True,
        )
    return json.loads(result.stdout)


def check_trial(run_dir, train, validation, condition, seed, head_digest, benchmark):
    control = CONDITIONS[condition] if condition in ("ordinary", "clipping") else None
    if train["control"] != control or train["public_head_sha256"] != head_digest or 3 in train["gpus"]:
        raise ValueError(f"Unexpected control, head, or GPU assignment in {run_dir}")
    configs = [read_json(run_dir / f"node-{i}/metrics.json") for i in range(3)]
    for i, report in enumerate(configs):
        config = report["config"]
        expected = {"task": "clinc150", "mode": "ring", "seed": seed, "node": i,
                    "rounds": 4, "local_steps": 3, "batch_size": 128, "clip": 1.0, "lr": 0.0002,
                    "partition_seed": 42, "eval_split": "validation", "eval_limit": None,
                    "train_examples": benchmark["shard_sizes"][i], "public_head_sha256": head_digest,
                    "clip_only": condition == "clipping", "no_dp": control is not None}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unmatched training schedule at {run_dir}, site {i}")
    privacy = None if control else json.loads(json.dumps(verify_run(run_dir)))
    if privacy != train["privacy"] or privacy != validation["privacy"]:
        raise ValueError(f"Privacy ledger differs across reports at {run_dir}")
    if privacy is not None and (privacy["epsilon"] > CONDITIONS[condition] or privacy["delta"] != 1e-5):
        raise ValueError(f"Wrong privacy budget at {run_dir}")
    score = validation["shared"]
    rank_zero = configs[0]["summary"]
    if score["eval_examples"] != benchmark["validation_records"] or any(
        score[key] != rank_zero[key] for key in ("macro_f1", "accuracy")
    ):
        raise ValueError(f"Unexpected shared validation score at {run_dir}")
    result = {"macro_f1": score["macro_f1"], "accuracy": score["accuracy"],
              "worst_site_macro_f1": min(score["site_macro_f1"]), "privacy": privacy,
              "seconds": train["seconds"], "gpus": train["gpus"],
              "max_peer_difference": validation["max_peer_difference"]}
    if condition == "clipping":
        counters = [round_metrics for report in configs for round_metrics in report["rounds"]]
        clipped = sum(item["clipped_examples"] for item in counters)
        total = sum(item["processed_examples"] for item in counters)
        if total != 3 * 4 * 3 * 128 or not 0 <= clipped <= total:
            raise ValueError(f"Missing or inconsistent clipping counts at {run_dir}")
        result.update(clipped_examples=clipped, processed_examples=total,
                      clip_fraction_by_site=[
                          sum(item["clipped_examples"] for item in report["rounds"]) / (4 * 3 * 128)
                          for report in configs
                      ])
    return result


def summarize(trials):
    by_condition = {
        condition: [next(row for row in trials if row["condition"] == condition and row["seed"] == seed)
                    for seed in SEEDS]
        for condition in CONDITIONS
    }

    def describe(values):
        return {"mean": fmean(values), "sd": stdev(values), "by_seed": values}

    scores = {condition: {metric: describe([r[metric] for r in rows]) for metric in METRICS}
              for condition, rows in by_condition.items()}
    pairs = {"clipping_cost": ("ordinary", "clipping"),
             **{f"noise_cost_{c}": ("clipping", c) for c in ("dp1", "dp2", "dp4")},
             **{f"combined_gap_{c}": ("ordinary", c) for c in ("dp1", "dp2", "dp4")}}
    differences = {
        label: {metric: describe([
            100 * (high[metric] - low[metric])
            for high, low in zip(by_condition[upper], by_condition[lower], strict=True)
        ]) for metric in METRICS}
        for label, (upper, lower) in pairs.items()
    }
    return {"scores": scores, "differences_points": differences}


def run_study(args):
    head = args.pilot_dir / "public-head"
    benchmark = read_benchmark(args.data_dir, "clinc150")
    if benchmark.get("partition_seed", benchmark["seed"]) != 42:
        raise ValueError("The matched study uses CLINC150 partition 42")
    audit = read_json(args.partition_audit)
    if audit["partition_seed"] != 42 or audit["shard_sizes"] != benchmark["shard_sizes"]:
        raise ValueError("The audit must describe the same prepared partition")
    head_digest = read_json(head / "calibration.json")["head_sha256"]
    sigmas = {cap: calibrate_noise(benchmark["shard_sizes"], 128, 12, cap, 1e-5) for cap in (1, 2, 4)}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise ValueError("The study has already completed")
    trials = []
    for seed in SEEDS:
        # Measure clipping first. Reuse the verified ordinary and ε≈2 pilot for seed 42.
        for condition in ("clipping", "ordinary", "dp2", "dp1", "dp4"):
            name = f"{condition}-{seed}"
            prior = {"ordinary": "public", "dp2": "ring"}.get(condition) if seed == 42 else None
            folder = args.pilot_dir if prior else args.output
            artifact = prior or name
            run_dir = folder / artifact
            train_path = folder / f"{artifact}.training.json"
            validation_path = folder / f"{artifact}.validation.json"
            settings = CONDITIONS[condition]
            if not train_path.exists():
                if prior:
                    raise ValueError(f"Missing verified pilot reference {train_path}")
                print(f"Training {name}", flush=True)
                cap = settings if isinstance(settings, int) else 2
                control = settings if isinstance(settings, str) else None
                raw = run_trial(args.data_dir, args.output, name, task="clinc150", mode="ring", nodes=3,
                                batch=128, steps=3, lr=0.0002, clip=1.0, sigma=sigmas[cap], cap=cap,
                                seed=seed, public_head=head, local_timing=True, control=control)
                save_json(train_path, raw)
            if not validation_path.exists():
                if prior:
                    raise ValueError(f"Missing verified pilot scores {validation_path}")
                save_json(validation_path, replay_score(args, run_dir, name, head))
            trial = check_trial(run_dir, read_json(train_path), read_json(validation_path),
                                condition, seed, head_digest, benchmark)
            trial.update(condition=condition, seed=seed, reused_pilot=bool(prior))
            trials.append(trial)
            save_json(args.output / "trials.json", trials)
            print(f"Verified {name} ({len(trials)}/15), F1={trial['macro_f1']:.6f}", flush=True)
    save_json(args.output / "summary.json", {"partition_seed": 42, "seeds": SEEDS, **summarize(trials)})
    print("Completed the CLINC150 clipping and privacy budget study.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--partition-audit", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run_study(parser.parse_args())


if __name__ == "__main__":
    main()

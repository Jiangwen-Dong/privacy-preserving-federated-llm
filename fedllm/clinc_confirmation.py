"""Confirm the matched CLINC150 LoRA comparison and score the locked test."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, stdev

from .clipping_study import read_json, save_json
from .data import MODEL_ID, MODEL_REVISION, benchmark_tokenizer, read_benchmark, read_records
from .model import DEFAULT_LORA_RANK
from .partition_audit import audit_partition
from .prepare import CLINC150_SOURCE_SHA256, text_key
from .residual_head import calibrate_noise
from .utility_study import DELTA, choose_cards, run_trial

SEEDS = (42, 43, 44)
MODES = ("local", "central", "ring")
RECIPE = {"rounds": 4, "local_steps": 3, "batch_size": 128, "eval_batch_size": 32,
          "clip": 1.0, "lr": 0.0002, "max_length": 64}
MARGIN_POINTS = 0.50


def inspect_data(source):
    raw = (source / "clinc150-source.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CLINC150_SOURCE_SHA256:
        raise ValueError("CLINC150 publisher source checksum mismatch")
    publisher = json.loads(raw)
    labels = sorted({label for _, label in publisher["train"]})
    label_ids = {label: index for index, label in enumerate(labels)}
    reference = source / "clinc150-42"
    audits = {}
    train_inputs = None
    for partition in SEEDS:
        data = source / f"clinc150-{partition}"
        benchmark = read_benchmark(data, "clinc150")
        audit = audit_partition(data, reference)
        if (benchmark["label_names"] != labels or audit["partition_seed"] != partition
                or audit["alpha"] != 0.5 or len(audit["shard_sizes"]) != 3
                or sum(audit["shard_sizes"]) != 13495
                or min(audit["pairwise_total_variation"].values()) < 0.5):
            raise ValueError(f"Unexpected prepared CLINC150 partition {partition}")
        training = [row for site in range(3) for row in read_records(data / f"node-{site}/train.jsonl")]
        pool = {(row["text"], row["label"]) for row in training}
        if train_inputs is None:
            train_inputs = pool
        if pool != train_inputs:
            raise ValueError("Prepared client partitions use different training inputs")
        audits[partition] = audit
    public = {split: read_records(reference / f"public/{split}.jsonl")
              for split in ("calibration", "validation", "test")}
    for split, publisher_name in (("validation", "val"), ("test", "test")):
        expected = [{"text": text, "label": label_ids[label]} for text, label in publisher[publisher_name]]
        if public[split] != expected:
            raise ValueError(f"Prepared {split} differs from the official in-scope split")
    calibration = public["calibration"]
    calibration_keys = {text_key(row["text"]) for row in calibration}
    holdout_keys = {text_key(row["text"]) for split in ("validation", "test") for row in public[split]}
    expected_pool = {(text, label_ids[label]) for text, label in publisher["train"]
                     if text_key(text) not in calibration_keys | holdout_keys}
    if (len(labels) != 150 or len(calibration_keys) != 1500
            or any(sum(row["label"] == label for row in calibration) != 10 for label in range(150))
            or train_inputs != expected_pool):
        raise ValueError("Unexpected public calibration or private simulation pool")
    tokenizer = benchmark_tokenizer()
    counts = {
        split: [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
        for split, texts in {"train": sorted(text for text, _ in train_inputs),
                            **{key: [row["text"] for row in rows] for key, rows in public.items()}}.items()
    }
    lengths = {split: {"examples": len(values), "max_tokens": max(values),
                       "over_context_limit": sum(value > RECIPE["max_length"] for value in values)}
               for split, values in counts.items()}
    return audits, lengths


def study_cases(source, output, sigmas, fresh):
    cases = []
    pilot = source / "clinc-pilot"
    curve = source / "clinc-privacy-curve"
    for cap, partitions in ((2, SEEDS), (1, (42,))):
        for partition in partitions:
            for seed in SEEDS:
                for mode in MODES:
                    name = f"p{partition}-s{seed}-e{cap}-{mode}"
                    prior = None
                    if not fresh and partition == 42:
                        if cap == 2 and seed == 42:
                            prior = pilot / mode
                        elif mode == "ring":
                            prior = curve / f"dp{cap}-{seed}"
                    cases.append(dict(name=name, partition=partition, seed=seed, mode=mode, cap=cap,
                                      sigma=sigmas[partition, cap], path=str(prior or output / name),
                                      reused=prior is not None, control=None))
    for seed in SEEDS:
        for control in ("ordinary", "clipping"):
            prior = pilot / "public" if seed == 42 and control == "ordinary" else curve / f"{control}-{seed}"
            cases.append(dict(name=f"p42-s{seed}-{control}", partition=42, seed=seed, mode="ring",
                              cap=None, sigma=None, path=str(prior), reused=True, control=control))
    return cases


def verify_score(case, score, reports, split, audit, head_sha):
    rank = case.get("lora_rank", DEFAULT_LORA_RANK)
    head_only = case.get("head_only", False)
    for site, report in enumerate(reports):
        config = report["config"]
        expected = {**RECIPE, "task": "clinc150", "model": MODEL_ID, "model_revision": MODEL_REVISION,
                    "mode": case["mode"], "seed": case["seed"], "partition_seed": case["partition"],
                    "partition_alpha": 0.5, "node": site, "shard_id": site, "world_size": 3,
                    "train_examples": audit["shard_sizes"][site], "public_head_sha256": head_sha,
                    "trainable_parameters": 134400 if head_only else 134400 + 67584 * rank,
                    "freeze_intent_head": False, "eval_limit": None,
                    "eval_split": "validation", "device": "cuda", "local_timing": True,
                    "no_dp": case["control"] is not None, "clip_only": case["control"] == "clipping"}
        if case["cap"] is not None:
            expected.update(max_epsilon=case["cap"], delta=DELTA, noise_multiplier=case["sigma"])
        mismatch = {key: (config.get(key), value) for key, value in expected.items()
                    if config.get(key) != value}
        if config.get("lora_rank", DEFAULT_LORA_RANK) != rank:
            mismatch["lora_rank"] = (config.get("lora_rank"), rank)
        if config.get("head_only", False) != head_only:
            mismatch["head_only"] = (config.get("head_only"), head_only)
        if mismatch:
            raise ValueError(f"{case['name']}, site {site}: unmatched configuration {mismatch}")
    privacy = score["privacy"]
    if case["cap"] is None:
        if privacy is not None:
            raise ValueError("Expected an ordinary or clipping-only public control")
    elif privacy["epsilon"] > case["cap"] or privacy["delta"] != DELTA:
        raise ValueError(f"{case['name']}: wrong verified privacy budget")
    count = 3000 if split == "validation" else 4500
    if case["mode"] == "local":
        scores = {"local": {key: fmean(c[key] for c in score["clients"])
                            for key in ("macro_f1", "accuracy", "eval_examples")}}
        scores["local"]["site_macro_f1"] = [c["site_macro_f1"][0] for c in score["clients"]]
        scores.update(factor=score["one_time_average"], effective=score["one_time_effective_average"])
    else:
        scores = {case["control"] or case["mode"]: score["shared"]}
    if "public_head" in score:
        scores["public_head"] = score["public_head"]
    if any(row["eval_examples"] != count for row in scores.values()):
        raise ValueError(f"{case['name']}: incorrect {split} score count")
    return {method: {**result, "worst_site_macro_f1": min(result["site_macro_f1"])}
            for method, result in scores.items()}


def score_case(case, split, args, head, audit, head_sha, card):
    partition = case["partition"]
    run = Path(case["path"])
    reports = [read_json(run / f"node-{site}/metrics.json") for site in range(3)]
    name = case["name"]
    score_path = args.output / f"{name}.{split}.json"
    command = [sys.executable, "-m", "fedllm.lora_evaluate", "--run-dir", str(run),
               "--data-dir", str(args.source / f"clinc150-{partition}"), "--public-head", str(head),
               "--partition-audit", str(args.output / f"audit-{partition}.json"), "--split", split,
               "--effective-average"]
    if case["mode"] == "local" and case["seed"] == 42 and case["cap"] == 2:
        command.append("--score-public-head")
    with (args.output / f"{name}.{split}.log").open("a", encoding="utf-8") as log:
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, check=True,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": card[1]})
    score = json.loads(process.stdout)
    results = verify_score(case, score, reports, split, audit, head_sha)
    save_json(score_path, score)
    result = {"case": case, "scores": results, "privacy": score["privacy"],
            "max_peer_difference": score.get("max_peer_difference"),
            "effective_average_relative_error": score.get("effective_average_relative_error"),
            "trainable_parameters": reports[0]["config"]["trainable_parameters"],
            "train_seconds": max(report["summary"]["total_train_s"] for report in reports),
            "peak_train_vram_bytes": max(report["summary"]["peak_train_vram_bytes"] for report in reports),
            "sent_payload_bytes": sum(row["sent_payload_bytes"] for report in reports for row in report["rounds"])}
    if case["control"] == "clipping":
        result["clip_fraction_by_site"] = [sum(row["clipped_examples"] for row in report["rounds"])
                                          / sum(row["processed_examples"] for row in report["rounds"])
                                          for report in reports]
    return result


def comparison(rows):
    methods = {method: {(row["case"]["partition"], row["case"]["seed"]): row["scores"][method]
                        for row in rows if method in row["scores"]}
               for method in ("local", "factor", "effective", "central", "ring", "public_head",
                              "ordinary", "clipping")}
    metrics = ("macro_f1", "accuracy", "worst_site_macro_f1")
    averages = {method: {metric: {"mean": fmean(values), "sd": stdev(values) if len(values) > 1 else 0.0}
                         for metric in metrics if (values := [row[metric] for row in scores.values()])}
                for method, scores in methods.items() if scores}
    contrasts = {}
    for left, right in (("ring", "effective"), ("central", "effective"), ("ring", "local"),
                        ("ring", "central"), ("effective", "factor"), ("clipping", "ordinary"),
                        ("clipping", "ring")):
        keys = sorted(methods[left].keys() & methods[right].keys())
        if not keys:
            continue
        contrast = {}
        for metric in metrics:
            by_partition = {}
            for key in keys:
                change = 100 * (methods[left][key][metric] - methods[right][key][metric])
                by_partition.setdefault(key[0], []).append(change)
            resamples = random.Random(20261201)
            groups = list(by_partition.values())
            draws = sorted(fmean(value for group in resamples.choices(groups, k=len(groups))
                                  for value in resamples.choices(group, k=len(group)))
                           for _ in range(10000))
            contrast[metric] = {"mean_points": fmean(value for group in groups for value in group),
                                "ci95_points": [draws[249], draws[9749]], "by_partition": by_partition}
        contrasts[f"{left}_minus_{right}"] = contrast
    return {"scores": averages, "contrasts": contrasts}


def train_case(case, args, head, devices):
    raw = run_trial(args.source / f"clinc150-{case['partition']}", args.output, case["name"],
                    task="clinc150", mode=case["mode"], nodes=3, batch=RECIPE["batch_size"],
                    steps=RECIPE["local_steps"], lr=RECIPE["lr"], clip=RECIPE["clip"],
                    sigma=case["sigma"], cap=case["cap"], seed=case["seed"], devices=devices,
                    public_head=head, local_timing=True, lora_rank=case.get("lora_rank"),
                    head_only=case.get("head_only", False),
                    partition_audit=args.output / f"audit-{case['partition']}.json",
                    control={"clipping": "--clip-only", "ordinary": "--no-dp"}.get(case["control"]))
    save_json(args.output / f"{case['name']}.training.json", raw)


def run_study(args):
    if version("dp-accounting") != "0.6.0":
        raise ValueError("Confirmation uses dp-accounting 0.6.0")
    args.output.mkdir(parents=True, exist_ok=True)
    audits, lengths = inspect_data(args.source)
    for partition, audit in audits.items():
        save_json(args.output / f"audit-{partition}.json", audit)
    sigmas = {(partition, cap): calibrate_noise(audit["shard_sizes"], RECIPE["batch_size"],
                                               RECIPE["rounds"] * RECIPE["local_steps"], cap, DELTA)
              for partition, audit in audits.items() for cap in ((1, 2) if partition == 42 else (2,))}
    head = args.source / "clinc-pilot/public-head"
    head_sha = read_json(head / "calibration.json")["head_sha256"]
    cases = study_cases(args.source, args.output, sigmas, args.fresh)
    protocol = {"recipe": RECIPE, "dataset_input_lengths": lengths, "delta": DELTA,
                "model_revision": MODEL_REVISION, "head_sha256": head_sha,
                "primary_comparator": "effective", "minimum_gain_points": MARGIN_POINTS,
                "software": {name: version(name) for name in ("torch", "transformers", "peft", "dp-accounting")},
                "cases": cases}
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing study uses a different locked protocol")
    save_json(protocol_path, protocol)
    print(json.dumps(lengths), flush=True)

    pending = [case for case in cases if not case["reused"]
               and not (args.output / f"{case['name']}.training.json").exists()]
    while pending:
        cards = choose_cards(min(args.parallel, len(pending)) * 3, up_to=True)
        if len(cards) < 3:
            cards = choose_cards(3)
        batch = pending[:len(cards) // 3]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [pool.submit(train_case, case, args, head, cards[i * 3:(i + 1) * 3])
                       for i, case in enumerate(batch)]
            for future in futures:
                future.result()
        pending = pending[len(batch):]

    for split in ("validation", "test"):
        rows = []
        while len(rows) < len(cases):
            cards = choose_cards(min(args.parallel, len(cases) - len(rows)), up_to=True)
            with ThreadPoolExecutor(max_workers=len(cards)) as pool:
                futures = [pool.submit(score_case, case, split, args, head, audits[case["partition"]], head_sha, card)
                           for case, card in zip(cases[len(rows):], cards)]
                rows.extend(future.result() for future in futures)
            print(f"Verified {split}: {len(rows)}/{len(cases)}", flush=True)
        primary = [row for row in rows if row["case"]["cap"] == 2]
        summary = {"primary": comparison(primary),
                   "partition42_privacy": {str(cap): comparison([
                       row for row in rows if row["case"]["partition"] == 42 and row["case"]["cap"] in (cap, None)
                   ]) for cap in (1, 2)}, "rows": rows}
        contrasts = summary["primary"]["contrasts"]["ring_minus_effective"]
        mean = contrasts["macro_f1"]["mean_points"]
        low, high = contrasts["macro_f1"]["ci95_points"]
        summary["utility_decision"] = ("retain_one_time" if high < MARGIN_POINTS else
                                       "advance_repeated" if mean >= MARGIN_POINTS and low > 0
                                       and contrasts["worst_site_macro_f1"]["mean_points"] >= 0
                                       else "inconclusive")
        save_json(args.output / f"{split}-summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Prepared CLINC150 splits and pilot artifacts.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, choices=(1, 2), default=2)
    parser.add_argument("--fresh", action="store_true", help="Train all DP arms afresh in the locked matrix.")
    run_study(parser.parse_args())


if __name__ == "__main__":
    main()

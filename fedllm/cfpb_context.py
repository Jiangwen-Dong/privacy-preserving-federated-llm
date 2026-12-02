"""Replay the two context lengths on June CFPB cases and size an independent evaluation."""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from .cfpb_uncertainty import daily_confusions, june_rows, paired_intervals
from .data import MODEL_REVISION, benchmark_tokenizer, encode_records, manifest_digest, read_benchmark
from .lora_evaluate import install_tensors
from .metrics import classification_scores
from .model import build_model
from .one_time import adapter_digest
from .public_head import initialize_public_head
from .utility_study import choose_cards
from .verify import verify_run


def summarize(days, mortgage):
    sites = torch.from_numpy(days.sum(axis=0))
    pooled = classification_scores(sites.sum(0))
    scores = [classification_scores(site)["macro_f1"] for site in sites]
    support = sites[:, mortgage].sum(1)
    if (support == 0).any():
        raise ValueError("Mortgage recall requires positive support in every company")
    return {**pooled, "site_macro_f1": scores, "worst_site_macro_f1": min(scores),
            "mortgage_support": support.tolist(), "mortgage_correct": sites[:, mortgage, mortgage].tolist(),
            "mortgage_recall": (sites[:, mortgage, mortgage].double() / support).tolist()}


def advance(contrasts):
    if len(contrasts) != 2:
        raise ValueError("The context decision requires both prespecified seeds")
    return (sum(c["worst_site"]["difference_points"] for c in contrasts) / 2 >= 0.50
            and all(c["worst_site"]["ci95_points"][0] > 0 and c["pooled"]["ci95_points"][0] > -0.50
                    for c in contrasts))


def independent_size(contrasts, support):
    # SE is based on 30 paired days. Project it with inverse square-root scaling.
    z = NormalDist().inv_cdf
    days = [{k: math.ceil(30 * ((z(.975) + z(.90)) * v["bootstrap_se_points"] / .50) ** 2)
             for k, v in c.items()} for c in contrasts]
    records = math.ceil(.25 * (z(.975) / .05) ** 2)
    return {"noninferiority_days_by_seed": days, "noninferiority_days": max(max(d.values()) for d in days),
            "mortgages_per_site": records, "months_at_june_rate": [math.ceil(records / n) for n in support]}


def read_json(path):
    return json.loads(path.read_text())


def profile_inference(model, sets, classes, device):
    """Measure fixed-batch June scoring after tokenization and model loading."""
    timings = {n: [] for n in sets}
    for n in sets:
        daily_confusions(model, sets[n], classes, device, 32)
    for repeat in range(4):
        for n in sorted(sets, reverse=bool(repeat % 2)):
            torch.cuda.synchronize(device)
            started = perf_counter()
            daily_confusions(model, sets[n], classes, device, 32)
            torch.cuda.synchronize(device)
            timings[n].append(perf_counter() - started)
    return {"gpu": torch.cuda.get_device_name(device), "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "examples": sum(len(dataset) for dataset, _ in sets[256]), "batch": 32, "seconds": timings,
            "median_seconds": {n: float(np.median(times)) for n, times in timings.items()}}


@torch.no_grad()
def evaluate(data, study, context, device, *, timing_only=False):
    audit = read_json(data / "audit.json")
    benchmark = read_benchmark(data, "cfpb")
    if manifest_digest(audit) != benchmark["audit_sha256"]:
        raise ValueError("Unexpected company audit")
    protocol = read_json(study / "protocol.json")
    if protocol["audit_sha256"] != benchmark["audit_sha256"]:
        raise ValueError("Pilot and current audits differ")
    tokenizer = benchmark_tokenizer()
    labels = benchmark["label_names"]
    sites = len(benchmark["companies"])
    model_data = SimpleNamespace(label_names=labels, pad_token_id=tokenizer.pad_token_id, benchmark=benchmark)
    sets = {256: [], 512: []}
    lengths = []
    for site, (rows, days) in enumerate(june_rows(data, audit, sites)):
        sizes = np.asarray(tokenizer([r["text"] for r in rows], truncation=False, return_length=True)["length"])
        lengths.append({"count": len(rows), "exceeding": {n: int((sizes > n).sum()) for n in sets},
                        "days_sha256": hashlib.sha256((data / f"node-{site}/validation-days.json").read_bytes()).hexdigest()})
        for n in sets:
            sets[n].append((encode_records(rows, tokenizer, n), days))
    model = build_model("cfpb", model_data, device).eval()
    head = initialize_public_head(model, model_data, study / "public-head", 256)
    if timing_only:
        return profile_inference(model, sets, len(labels), device)
    mortgage = labels.index("Mortgage")
    public_days = {n: daily_confusions(model, sets[n], len(labels), device, 32) for n in sets}
    public = {n: summarize(days, mortgage) for n, days in public_days.items()}
    expected_public = read_json(study / "head-only.json")["scores"]["public_head"]
    if device.type == "cuda" and not np.allclose(public[256]["site_macro_f1"], expected_public["site_macro_f1"],
                                                 atol=1e-7, rtol=0):
        raise ValueError("Public initializer replay differs from the original")

    results = []
    for seed in (42, 43):
        parent, prefix = (study, "") if seed == 42 else (study / "paired-local", "paired-")
        arms = {"head256": (parent / (prefix + "head-only"), 256), "rank8": (parent / (prefix + "rank8"), 256),
                "head512": (context / f"head-512-seed-{seed}", 512)}
        matrices, scores, costs, local, receipts = {}, {}, {}, {}, {}
        for arm, (run, length) in arms.items():
            reports = [read_json(run / f"node-{i}/metrics.json") for i in range(sites)]
            cfg = reports[0]["config"]
            ledger = verify_run(run)
            expected = {"seed": seed, "mode": "one-time", "task": "cfpb", "eval_split": "validation",
                        "eval_limit": None, "max_length": length, "public_head_sha256": head,
                        "head_only": arm != "rank8", "lora_rank": 8, "freeze_lora_a": False,
                        "partition_audit_sha256": manifest_digest(audit), "benchmark_sha256": manifest_digest(benchmark),
                        "model_revision": MODEL_REVISION, "batch_size": 32, "eval_batch_size": 32, "lr": .0002,
                        "rounds": 4, "local_steps": 3, "clip": 1., "noise_multiplier": protocol["noise_multiplier"],
                        "max_epsilon": 2, "delta": 1e-5}
            if (any(r["config"].get(k) != v for r in reports for k, v in expected.items())
                    or any((r["config"].get("public_head_max_length") or length) != 256 for r in reports)):
                raise ValueError(f"Unexpected configuration for {run}")
            receipt = ledger["release_receipt"]
            receipts[arm] = receipt
            for i in range(sites):
                tensors = load_file(run / f"node-{i}/adapter/adapter_model.safetensors")
                if adapter_digest(tensors) != receipt["adapter_sha256"]:
                    raise ValueError(f"Site {i} checkpoint differs from the confirmed release")
            install_tensors(model, tensors)
            scores[arm] = {}
            for n in sets:
                days = daily_confusions(model, sets[n], len(labels), device, cfg["eval_batch_size"])
                if days.sum(axis=(0, 3)).tolist() != audit["site_split_label_counts"]["validation"]:
                    raise ValueError("Day-grouped support differs from the validation audit")
                matrices[arm, n] = days
                scores[arm][n] = summarize(days, mortgage)
            if device.type == cfg["device"]:
                for key in ("macro_f1", "accuracy"):
                    logged = [r["summary"][key] for r in reports]
                    replay = [classification_scores(torch.from_numpy(m))[key] for m in matrices[arm, length].sum(0)]
                    if not np.allclose(replay, logged, atol=1e-7, rtol=0):
                        raise ValueError(f"Replay differs from the training-time {key}")
            trial = read_json(run.with_suffix(".json"))
            costs[arm] = {key: trial[key] for key in ("gpus", "seconds", "peak_train_vram_bytes",
                                                       "process_wall_seconds", "sent_payload_bytes")}
            if cfg.get("compare_local", False):
                pooled = reports[0]["summary"]["pooled_local_before_release"]
                if (any(r["summary"]["pooled_local_before_release"] != pooled for r in reports)
                        or pooled["eval_examples"] != scores[arm][length]["eval_examples"]
                        or any(r["summary"]["local_before_release"]["eval_examples"] != lengths[i]["count"]
                               for i, r in enumerate(reports))):
                    raise ValueError("Independent local comparison has different support")
                local[arm] = {**pooled, "site_macro_f1": [r["summary"]["local_before_release"]["macro_f1"]
                                                           for r in reports]}
        contrasts = {}
        for name, a, b in (("primary", ("head512", 512), ("head256", 256)),
                           ("inference_only", ("head256", 512), ("head256", 256)),
                           ("retraining", ("head512", 512), ("head256", 512)),
                           ("head_vs_rank8", ("head256", 256), ("rank8", 256))):
            contrasts[name] = paired_intervals(np.stack([matrices[a], matrices[b]]), include_se=True)
        # Secondary comparisons use the same publicly available narratives at inference length 512.
        diagnostics = {arm: paired_intervals(np.stack([matrices[arm, 512], public_days[512]]))
                       for arm in ("head256", "head512")}
        head_vs_rank_long = paired_intervals(np.stack([matrices["head256", 512], matrices["rank8", 512]]),
                                             include_se=True)
        results.append({"seed": seed, "scores": scores, "local": local, "contrasts": contrasts,
                        "vs_public_at_512": diagnostics, "head_vs_rank8_at_512": head_vs_rank_long,
                        "costs": costs, "receipts": receipts})
    return {"companies": benchmark["companies"], "public": public, "validation_lengths": lengths, "runs": results,
            "advance": {name: advance([r["contrasts"][name] for r in results]) for name in ("primary", "inference_only")},
            "sizing": independent_size([r["contrasts"]["head_vs_rank8"] for r in results], public[256]["mortgage_support"]),
            "sizing_at_512_inference": independent_size([r["head_vs_rank8_at_512"] for r in results],
                                                        public[512]["mortgage_support"])}


def score_on_selected_gpu(args, uuid):
    device = torch.device("cuda:0")
    actual = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    if torch.cuda.device_count() != 1 or actual != uuid.removeprefix("GPU-"):
        raise RuntimeError(f"CUDA resolved {actual} but the idle physical card selected was {uuid}")
    report = evaluate(args.data, args.study, args.context, device, timing_only=args.timing_only)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "study", "context", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--timing-only", action="store_true",
                        help="Benchmark scoring time at both lengths using the common public initializer.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    _, uuid = choose_cards(1)[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    # The evaluation worker inherits its device mask before PyTorch or PEFT can initialize CUDA.
    worker = multiprocessing.get_context("spawn").Process(target=score_on_selected_gpu, args=(args, uuid))
    worker.start()
    worker.join()
    raise SystemExit(0 if worker.exitcode == 0 else 1)

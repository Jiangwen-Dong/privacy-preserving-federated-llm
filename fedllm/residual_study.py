"""Run and score the matched public-data study of private residual heads."""

import argparse
import itertools
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from statistics import fmean

import torch
from safetensors.torch import load_file

from .metrics import macro_f1
from .residual_head import (
    DIAGONAL_VIEWS, calibrate_noise, predict_residual, public_evaluation, read_metadata,
    score_residual,
)
from .verify import verify_run

DELTA = 1e-5
ROUNDS = 10
LOCAL_STEPS = 10
CLIP = 0.5
SEEDS = (42, 43, 44)


def run_trial(cache_dir, root, name, recipe, *, seed, mode="ring", no_dp=False):
    output = root / name
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=3",
        "--master-addr=127.0.0.1", f"--master-port={port}",
        "-m", "fedllm.residual_head", "--cache-dir", str(cache_dir), "--run-dir", str(output),
        "--mode", mode, "--feature-view", recipe["view"], "--rounds", str(ROUNDS),
        "--local-steps", str(LOCAL_STEPS), "--batch-size", str(recipe["batch"]), "--clip", str(CLIP),
        "--lr", str(recipe["lr"]), "--noise-multiplier", str(recipe["sigma"]),
        "--max-epsilon", str(recipe["cap"]), "--delta", str(DELTA), "--seed", str(seed),
    ]
    if no_dp:
        command.append("--no-dp")
    log_path = root / f"{name}.log"
    print(f"Running {name}", flush=True)
    with log_path.open("x", encoding="utf-8") as stream:
        process = subprocess.run(
            command,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
            stdout=stream, stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError(f"{name} failed\n{log_path.read_text()[-6000:]}")

    reports = [json.loads((output / f"node-{rank}/metrics.json").read_text()) for rank in range(3)]
    summaries = [report["summary"] for report in reports]
    privacy = None if no_dp else verify_run(output)
    peer_difference = None
    if mode != "local":
        weights = [load_file(output / f"node-{rank}/residual.safetensors")["weight"] for rank in range(3)]
        for weight in weights[1:]:
            torch.testing.assert_close(weights[0], weight, rtol=1e-5, atol=1e-6)
        peer_difference = max((weights[0] - other).abs().max().item() for other in weights[1:])
    result = {
        "name": name, "mode": mode, "seed": seed, "recipe": recipe,
        "validation_f1": fmean(summary["macro_f1"] for summary in summaries),
        "validation_accuracy": fmean(summary["accuracy"] for summary in summaries),
        "client_validation_f1": [summary["macro_f1"] for summary in summaries],
        "public_validation_f1": summaries[0]["public_baseline"]["macro_f1"],
        "verified_privacy": privacy, "max_peer_difference": peer_difference,
        "training_seconds": summaries[0]["max_train_s"],
        "mean_max_round_s": fmean(
            max(report["rounds"][index]["round_s"] for report in reports)
            for index in range(ROUNDS)
        ),
        "sent_payload_bytes": sum(
            info["sent_payload_bytes"] for report in reports for info in report["rounds"]
        ),
    }
    print(json.dumps(result), flush=True)
    return result


def save_report(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validation_study(cache, root, *, structured=False):
    root.mkdir(parents=True, exist_ok=False)
    public = read_metadata(cache / "public")
    sizes = public["benchmark"]["shard_sizes"]
    cap = 2.0
    if structured:
        views, batches, rates = DIAGONAL_VIEWS, (512,), (0.015, 0.05)
    else:
        views, batches, rates = ("full", "pca128"), (128, 512), (0.003, 0.015)
    sigmas = {batch: calibrate_noise(sizes, batch, ROUNDS * LOCAL_STEPS, cap, DELTA)
              for batch in batches}
    report = {"status": "screening", "screen": [], "confirmation": []}

    for view, batch, lr in itertools.product(views, batches, rates):
        recipe = {"view": view, "batch": batch, "lr": lr, "sigma": sigmas[batch], "cap": cap}
        trial = run_trial(cache, root, f"screen-{view}-{batch}-{lr}", recipe, seed=41)
        report["screen"].append(trial)
        save_report(root / "validation.json", report)

    selected = max(report["screen"], key=lambda item: item["validation_f1"])
    recipe = selected["recipe"]
    report.update(status="confirmation", selection=recipe)
    report["control"] = run_trial(cache, root, "public-clipped-ring", recipe, seed=42, no_dp=True)
    save_report(root / "validation.json", report)
    for mode, seed in itertools.product(("local", "central", "ring"), SEEDS):
        trial = run_trial(cache, root, f"matched-{mode}-{seed}", recipe, seed=seed, mode=mode)
        report["confirmation"].append(trial)
        save_report(root / "validation.json", report)
    ring = [item for item in report["confirmation"] if item["mode"] == "ring"]
    gain = fmean(item["validation_f1"] - item["public_validation_f1"] for item in ring)
    report.update(status="complete", ring_validation_gain=gain, official_test_allowed=gain >= 0.01)
    save_report(root / "validation.json", report)


def score_official(cache, root):
    report = json.loads((root / "validation.json").read_text())
    if report["status"] != "complete" or not report["official_test_allowed"]:
        raise ValueError("Complete the validation study and pass its official-test gate first")
    output = root / "official-test.json"
    if output.exists():
        raise ValueError(f"Official test has already been scored at {output}")
    view = report["selection"]["view"]
    evaluation, classes = public_evaluation(cache, view, "test")
    diagonal = view in DIAGONAL_VIEWS
    width = 2 if diagonal else evaluation.tensors[0].shape[1]
    results = {"public_baseline": score_residual(
        evaluation, torch.zeros(classes, width), diagonal=diagonal
    ), "arms": []}
    for trial in [report["control"], *report["confirmation"]]:
        ranks = range(3) if trial["mode"] == "local" else (0,)
        scores = []
        for rank in ranks:
            weight = load_file(root / trial["name"] / f"node-{rank}/residual.safetensors")["weight"]
            if weight.shape != (classes, width):
                raise ValueError("Residual weight shape disagrees with the test view")
            scores.append(score_residual(evaluation, weight, diagonal=diagonal))
        arm = {
            **trial, "test_f1": fmean(score["macro_f1"] for score in scores),
            "test_accuracy": fmean(score["accuracy"] for score in scores),
            "per_client_test": scores,
        }
        results["arms"].append(arm)
    save_report(output, results)
    print(json.dumps({
        "public_baseline": results["public_baseline"],
        "test_f1": {arm["name"]: arm["test_f1"] for arm in results["arms"]},
    }), flush=True)


def bootstrap_official(cache, root, samples):
    """Resample public test examples by intent and optionally resample runs."""
    validation = json.loads((root / "validation.json").read_text())
    report = json.loads((root / "official-test.json").read_text())
    view = validation["selection"]["view"]
    diagonal = view in DIAGONAL_VIEWS
    evaluation, classes = public_evaluation(cache, view, "test")
    labels = evaluation.tensors[2]
    width = 2 if diagonal else evaluation.tensors[0].shape[1]
    predictions = [predict_residual(evaluation, torch.zeros(classes, width), diagonal=diagonal)]
    for mode in ("local", "central", "ring"):
        trials = [arm for arm in report["arms"] if arm["mode"] == mode and arm["verified_privacy"]]
        if [arm["seed"] for arm in trials] != list(SEEDS):
            raise ValueError("Expected the three locked DP trials for each mode")
        for trial in trials:
            for rank in (range(3) if mode == "local" else (0,)):
                path = root / trial["name"] / f"node-{rank}/residual.safetensors"
                weight = load_file(path)["weight"]
                predictions.append(predict_residual(evaluation, weight, diagonal=diagonal))
    predictions = torch.stack(predictions)
    generator = torch.Generator().manual_seed(817)
    offsets = torch.arange(len(predictions))[:, None] * classes**2

    def scores(indices):
        index = offsets + labels[indices] * classes + predictions[:, indices]
        confusion = torch.bincount(index.flatten(), minlength=len(predictions) * classes**2)
        values = macro_f1(confusion.reshape(len(predictions), classes, classes))
        repeats = len(SEEDS)
        local, central, ring = values[1:].split((3 * repeats, repeats, repeats))
        return values[0], local.reshape(repeats, 3).mean(1), central, ring

    def differences(public, local, central, ring):
        return torch.stack((ring.mean() - local.mean(), ring.mean() - central.mean(),
                            ring.mean() - public))

    point = differences(*scores(torch.arange(len(labels))))
    draws = []
    for label in range(classes):
        group = (labels == label).nonzero().flatten()
        if len(group):
            draws.append(group[torch.randint(len(group), (samples, len(group)), generator=generator)])
    data_only, data_and_runs = [], []
    for indices in torch.cat(draws, dim=1):
        public, local, central, ring = scores(indices)
        data_only.append(differences(public, local, central, ring))
        rerun = [
            values[torch.randint(len(values), (len(values),), generator=generator)]
            for values in (local, central, ring)
        ]
        data_and_runs.append(differences(public, *rerun))
    quantiles = torch.tensor([0.025, 0.975])
    data_interval = torch.stack(data_only).quantile(quantiles, dim=0)
    run_interval = torch.stack(data_and_runs).quantile(quantiles, dim=0)
    names = ("ring_minus_local", "ring_minus_central", "ring_minus_public_head")
    result = {
        "resamples": samples, "test_examples": len(labels),
        "effects": {
            name: {"point": point[index].item(), "examples_95": data_interval[:, index].tolist(),
                   "examples_and_runs_95": run_interval[:, index].tolist()}
            for index, name in enumerate(names)
        },
    }
    save_report(root / "uncertainty.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test", "uncertainty"), default="validation")
    parser.add_argument("--structured", action="store_true", help="Screen the 154-parameter adapters.")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    torch.set_num_threads(1)
    if args.stage == "validation":
        validation_study(args.cache_dir, args.run_dir, structured=args.structured)
    elif args.stage == "test":
        score_official(args.cache_dir, args.run_dir)
    else:
        bootstrap_official(args.cache_dir, args.run_dir, args.bootstrap_samples)


if __name__ == "__main__":
    main()

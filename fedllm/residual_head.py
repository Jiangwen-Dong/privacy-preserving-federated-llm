"""Train a DP linear residual on locally cached frozen Qwen features."""

import argparse
import hashlib
import json
import math
import os
import random
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load, load_file, save_file
from torch.utils.data import TensorDataset

from .aggregation import aggregate_update, require_same_fingerprint
from .metrics import classification_scores
from .privacy import PrivacyLedger, training_epsilon

CACHE_IDENTITY = ("model_revision", "public_head_sha256", "benchmark", "max_length",
                  "feature_precision")
DIAGONAL_VIEWS = ("logit-diagonal", "prototype-diagonal")
FEATURE_VIEWS = ("full", "pca128", *DIAGONAL_VIEWS)


def residual_logits(features, starting_logits, weight, diagonal):
    if diagonal:
        return starting_logits + features * weight[:, 0] + weight[:, 1]
    return starting_logits + features @ weight.T


@torch.no_grad()
def clipped_gradient_sum(features, starting_logits, labels, weight, clip, *, diagonal=False):
    """Clip the full rank-one gradient of each record before summing it."""
    error = residual_logits(features, starting_logits, weight, diagonal).softmax(dim=1)
    error[torch.arange(len(labels), device=labels.device), labels] -= 1
    if diagonal:
        gradients = torch.stack([error * features, error], dim=2)
        norms = gradients.flatten(1).norm(dim=1)
        scales = (clip / norms.clamp_min(1e-12)).clamp(max=1)
        return (gradients * scales[:, None, None]).sum(dim=0)
    norms = error.norm(dim=1) * features.norm(dim=1)
    weights = (clip / norms.clamp_min(1e-12)).clamp(max=1)
    return (error * weights[:, None]).T @ features


def calibrate_noise(dataset_sizes, batch_size, steps, epsilon_cap, delta):
    """Select one multiplier against the smallest shard and verify the cap."""
    smallest = min(dataset_sizes)
    if not 0 < batch_size <= smallest:
        raise ValueError("Batch size must fit every client shard")
    target = epsilon_cap * 0.995

    def epsilon(sigma):
        return training_epsilon(smallest, batch_size, sigma, steps, delta)

    low, high = 0.0, 1.0
    while epsilon(high) > target:
        high *= 2
    for _ in range(18):
        middle = (low + high) / 2
        if epsilon(middle) > target:
            low = middle
        else:
            high = middle
    return high


def read_metadata(directory):
    return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))


def check_identity(public_metadata, other_metadata):
    if any(public_metadata[key] != other_metadata[key] for key in CACHE_IDENTITY):
        raise ValueError("Feature caches use different benchmark or public model settings")


def load_cache(path, center, projection, classes, expected_rows, view):
    stored = load_file(path)
    features, logits, labels = (stored[key] for key in ("features", "logits", "labels"))
    if features.shape != (expected_rows, len(center)) or logits.shape != (expected_rows, classes):
        raise ValueError(f"Unexpected cached feature shape at {path}")
    if labels.shape != (expected_rows,) or labels.dtype != torch.int64:
        raise ValueError(f"Invalid cached labels at {path}")
    if not ((labels >= 0) & (labels < classes)).all():
        raise ValueError(f"Out-of-range cached labels at {path}")
    if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
        raise ValueError(f"Non-finite cached features or logits at {path}")
    if view == "logit-diagonal":
        inputs = (logits / 4).tanh()
    elif view == "prototype-diagonal":
        inputs = F.normalize(features - center, dim=1) @ projection
    else:
        centered = features - center
        if projection is not None:
            centered = centered @ projection
        inputs = F.normalize(centered, dim=1)
    return TensorDataset(inputs, logits, labels)


def public_basis(root, view):
    directory = root / "public"
    metadata = read_metadata(directory)
    payload = (directory / "basis.safetensors").read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["basis_sha256"]:
        raise ValueError("Public projection checksum mismatch")
    tensors = load(payload)
    projection = tensors["pca128"] if view == "pca128" else None
    if view == "prototype-diagonal":
        directory = root / "prototypes"
        prototypes = read_metadata(directory)
        check_identity(metadata, prototypes)
        if prototypes["source_basis_sha256"] != metadata["basis_sha256"]:
            raise ValueError("Public prototypes use a different feature center")
        prototype_payload = (directory / "prototypes.safetensors").read_bytes()
        if hashlib.sha256(prototype_payload).hexdigest() != prototypes["prototype_sha256"]:
            raise ValueError("Public prototype checksum mismatch")
        projection = load(prototype_payload)["vectors"]
        metadata["basis_sha256"] = hashlib.sha256(payload + prototype_payload).hexdigest()
    return metadata, tensors["mean"], projection


def public_evaluation(root, view, split):
    metadata, center, projection = public_basis(root, view)
    classes = len(metadata["benchmark"]["label_names"])
    if split == "validation":
        directory = root / "public"
        rows = metadata["rows"]
    else:
        directory = root / "official-test"
        holdout_metadata = read_metadata(directory)
        check_identity(metadata, holdout_metadata)
        rows = holdout_metadata["rows"]
    evaluation = load_cache(directory / f"{split}.safetensors", center, projection, classes, rows, view)
    return evaluation, classes


@torch.no_grad()
def predict_residual(evaluation, weight, *, diagonal=False):
    features, logits, _ = evaluation.tensors
    return residual_logits(features, logits, weight, diagonal).argmax(dim=1)


def score_residual(evaluation, weight, *, diagonal=False):
    _, logits, labels = evaluation.tensors
    classes = logits.shape[1]
    predicted = predict_residual(evaluation, weight, diagonal=diagonal)
    confusion = torch.bincount(labels * classes + predicted, minlength=classes**2)
    return classification_scores(confusion.reshape(classes, classes))


def train(args, rank, nodes):
    public, center, projection = public_basis(args.cache_dir, args.feature_view)
    sizes = public["benchmark"]["shard_sizes"]
    if len(sizes) != nodes:
        raise ValueError("Process count disagrees with the prepared benchmark")
    client = args.cache_dir / f"node-{rank}"
    local = read_metadata(client)
    check_identity(public, local)
    if local["client"] != rank or local["rows"] != sizes[rank]:
        raise ValueError("Client feature cache has the wrong site or size")
    classes = len(public["benchmark"]["label_names"])
    train_data = load_cache(
        client / "train.safetensors", center, projection, classes, sizes[rank], args.feature_view
    )
    validation = load_cache(
        args.cache_dir / "public/validation.safetensors", center, projection, classes, public["rows"],
        args.feature_view,
    )
    if args.batch_size > min(sizes):
        raise ValueError("--batch-size exceeds a client shard")

    privacy = None
    if args.no_dp:
        sampler = random.Random(args.seed + rank)
        noise_rng = None
    else:
        sampler = random.SystemRandom()
        noise_rng = torch.Generator()
        noise_rng.seed()
        privacy = PrivacyLedger(
            sizes[rank], args.batch_size, args.clip, args.noise_multiplier, args.delta
        )
        if privacy.epsilon_after(args.rounds * args.local_steps) > args.max_epsilon:
            raise ValueError(f"Node {rank} planned ε exceeds --max-epsilon")

    config = {
        **vars(args), "cache_dir": str(args.cache_dir), "run_dir": str(args.run_dir),
        "node": rank, "world_size": nodes, "task": "banking77-residual",
        "eval_split": "validation", "train_examples": sizes[rank],
        "feature_extraction_precision": public["feature_precision"],
        "benchmark_sha256": hashlib.sha256(
            json.dumps(public["benchmark"], sort_keys=True).encode()
        ).hexdigest(),
        "public_head_sha256": public["public_head_sha256"],
        "public_basis_sha256": public["basis_sha256"],
    }
    if nodes > 1:
        shared = {key: value for key, value in config.items()
                  if key not in {"node", "cache_dir", "run_dir", "train_examples"}}
        require_same_fingerprint(hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).digest())
    output = args.run_dir / f"node-{rank}"
    output.mkdir(parents=True, exist_ok=False)
    diagonal = args.feature_view in DIAGONAL_VIEWS
    width = 2 if diagonal else train_data.tensors[0].shape[1]
    weight = torch.nn.Parameter(torch.zeros(classes, width))
    rounds = []
    start = perf_counter()
    for round_no in range(1, args.rounds + 1):
        step_start = perf_counter()
        initial = weight.detach().clone()
        optimizer = torch.optim.AdamW([weight], lr=args.lr)
        for _ in range(args.local_steps):
            indices = sampler.sample(range(len(train_data)), args.batch_size)
            features, starting_logits, labels = train_data[indices]
            summed = clipped_gradient_sum(
                features, starting_logits, labels, weight, args.clip, diagonal=diagonal
            )
            if privacy is not None:
                noise = torch.randn(summed.shape, generator=noise_rng, dtype=summed.dtype)
                summed.add_(noise, alpha=privacy.noise_stddev)
            weight.grad = summed.div_(args.batch_size)
            optimizer.step()
            if privacy is not None:
                privacy.steps += 1
        trained = perf_counter()
        delta = (weight.detach() - initial).flatten()
        averaged, sent = aggregate_update(delta, args.mode, rank, nodes, round_no)
        if args.mode != "local":
            with torch.no_grad():
                weight.copy_(initial + averaged.view_as(weight))
        finished = perf_counter()
        rounds.append({
            "round": round_no, "train_s": trained - step_start,
            "aggregation_s": finished - trained, "round_s": finished - step_start,
            "sent_payload_bytes": sent, "received_payload_bytes": sent,
            "completed_private_steps": 0 if privacy is None else privacy.steps,
        })
    seconds = perf_counter() - start
    scores = score_residual(validation, weight, diagonal=diagonal)
    baseline = score_residual(validation, torch.zeros_like(weight), diagonal=diagonal)
    epsilon = None if privacy is None else privacy.epsilon_after(privacy.steps)
    maximum = torch.tensor([epsilon or 0, seconds], dtype=torch.float64)
    if nodes > 1:
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    summary = {
        **scores, "public_baseline": baseline, "epsilon": epsilon,
        "delta": None if privacy is None else privacy.delta,
        "max_epsilon": None if privacy is None else maximum[0].item(),
        "privacy": None if privacy is None else privacy.evidence(),
        "total_train_s": seconds, "max_train_s": maximum[1].item(),
    }
    save_file({"weight": weight.detach()}, output / "residual.safetensors")
    (output / "metrics.json").write_text(json.dumps(
        {"config": config, "rounds": rounds, "summary": summary}, indent=2
    ) + "\n", encoding="utf-8")
    print(json.dumps({"node": rank, "mode": args.mode, **summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("local", "central", "ring"), default="ring")
    parser.add_argument("--feature-view", choices=FEATURE_VIEWS, default="full")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--max-epsilon", type=float, default=2.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dp", action="store_true", help="Clipped public-data control without noise")
    args = parser.parse_args()
    magnitudes = (args.lr, args.clip, args.noise_multiplier, args.max_epsilon, args.delta)
    if min(args.rounds, args.local_steps, args.batch_size) < 1 or any(
        not math.isfinite(value) or value <= 0 for value in magnitudes
    ) or args.delta >= 1:
        parser.error("Use positive finite training settings and 0 < delta < 1")

    rank = int(os.environ.get("RANK", "0"))
    nodes = int(os.environ.get("WORLD_SIZE", "1"))
    if nodes == 1 and args.mode != "local":
        parser.error("Ring and central modes require multiple torchrun ranks")
    torch.set_num_threads(1)
    if nodes > 1:
        dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    try:
        train(args, rank, nodes)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

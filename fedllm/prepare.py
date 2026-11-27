"""Prepare isolated training shards from the public Banking77 benchmark."""

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

from datasets import load_dataset
from flwr_datasets.partitioner import DirichletPartitioner

from .data import DATASET_ID, DATASET_REVISION


def text_key(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def clean_training_split(train, test):
    heldout_keys = {text_key(text) for text in test["text"]}
    seen = set()
    keep = []
    overlap = 0
    duplicates = 0
    for index, text in enumerate(train["text"]):
        key = text_key(text)
        if key in heldout_keys:
            overlap += 1
        elif key in seen:
            duplicates += 1
        else:
            keep.append(index)
            seen.add(key)
    return train.select(keep), overlap, duplicates


def select_validation(train, per_label, seed):
    by_label = defaultdict(list)
    for index, row in enumerate(train):
        by_label[row["label"]].append((text_key(row["text"]), index))

    sampler = random.Random(seed)
    selected = []
    for label, records in sorted(by_label.items()):
        if per_label >= len(records):
            raise ValueError(f"Public subset must leave training examples for label {label}")
        selected.extend(sampler.sample(sorted(records), per_label))
    keys = {key for key, _ in selected}
    return train.select([index for _, index in selected]), keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--validation-per-label", type=int, default=0)
    parser.add_argument("--calibration-per-label", type=int, default=0)
    args = parser.parse_args()
    if args.nodes < 1 or not 0 <= args.seed < 2**32:
        parser.error("--nodes must be positive and --seed must be a 32-bit unsigned integer")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive")
    if args.validation_per_label < 0 or args.calibration_per_label < 0:
        parser.error("Public subset sizes must be nonnegative")
    if args.calibration_per_label and not args.validation_per_label:
        parser.error("Calibration requires a separate validation split")

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    test = dataset["test"]
    train, overlap, duplicates = clean_training_split(dataset["train"], test)
    if args.nodes == 1:
        shards = [train]
    else:
        partitioner = DirichletPartitioner(
            num_partitions=args.nodes, partition_by="label",
            alpha=args.alpha, min_partition_size=64, seed=args.seed,
        )
        partitioner.dataset = train
        shards = [partitioner.load_partition(rank) for rank in range(args.nodes)]

    validation = None
    calibration = None
    if args.validation_per_label:
        validation, keys = select_validation(train, args.validation_per_label, args.seed)
        if args.calibration_per_label:
            remaining = train.select([
                index for index, value in enumerate(train["text"]) if text_key(value) not in keys
            ])
            calibration, calibration_keys = select_validation(
                remaining, args.calibration_per_label, args.seed + 1
            )
            keys.update(calibration_keys)
        shards = [
            shard.select([
                index for index, value in enumerate(shard["text"]) if text_key(value) not in keys
            ])
            for shard in shards
        ]
        if any(len(shard) < 64 for shard in shards):
            raise ValueError("Public subsets must leave at least 64 examples per shard")

    args.output.mkdir(parents=True, exist_ok=False)
    public = args.output / "public"
    public.mkdir()
    test.to_json(public / "test.jsonl", orient="records", lines=True)
    if validation is not None:
        validation.to_json(public / "validation.jsonl", orient="records", lines=True)
    if calibration is not None:
        calibration_path = public / "calibration.jsonl"
        calibration.to_json(calibration_path, orient="records", lines=True)

    shard_sizes = [len(shard) for shard in shards]
    metadata = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "nodes": args.nodes,
        "seed": args.seed,
        "alpha": args.alpha,
        "removed_train_test_overlaps": overlap,
        "removed_train_duplicates": duplicates,
        "train_records": sum(shard_sizes),
        "test_records": len(test),
        "validation_per_label": args.validation_per_label,
        "validation_records": len(validation) if validation is not None else 0,
        "label_names": train.features["label"].names,
        "shard_sizes": shard_sizes,
    }
    if calibration is not None:
        metadata.update(
            calibration_per_label=args.calibration_per_label,
            calibration_records=len(calibration),
            calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        )
    for rank, shard in enumerate(shards):
        node = args.output / f"node-{rank}"
        node.mkdir()
        shard.to_json(node / "train.jsonl", orient="records", lines=True)
    (public / "benchmark.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({**metadata, "label_names": len(metadata["label_names"])}))


if __name__ == "__main__":
    main()

"""Prepare isolated training shards from a pinned public intent benchmark."""

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

from datasets import ClassLabel, Dataset, Features, Value, load_dataset
from flwr_datasets.partitioner import DirichletPartitioner

from .data import BENCHMARKS

CLINC150_SOURCE_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"


def text_key(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def clean_training_split(train, test, validation=None):
    heldout_keys = {text_key(text) for text in test["text"]}
    if validation is not None:
        heldout_keys.update(text_key(text) for text in validation["text"])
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


def load_clinc150(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CLINC150_SOURCE_SHA256:
        raise ValueError("CLINC150 source checksum differs from the pinned publisher release")
    payload = json.loads(raw)
    names = sorted({label for _, label in payload["train"]})
    labels = {name: index for index, name in enumerate(names)}
    features = Features({"text": Value("string"), "label": ClassLabel(names=names)})
    splits = {}
    for name, key in (("train", "train"), ("validation", "val"), ("test", "test")):
        rows = [{"text": text, "label": labels[label]} for text, label in payload[key]]
        splits[name] = Dataset.from_list(rows, features=features)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("banking77", "clinc150"), default="banking77",
                        help="Use python -m fedllm.cfpb to prepare the official company archive.")
    parser.add_argument("--clinc-source", type=Path, help="Pinned publisher data_full.json for CLINC150.")
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partition-seed", type=int,
                        help="Override the client assignment seed while preserving the public split seed.")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--validation-per-label", type=int, default=0)
    parser.add_argument("--calibration-per-label", type=int, default=0)
    args = parser.parse_args()
    partition_seed = args.seed if args.partition_seed is None else args.partition_seed
    if args.nodes < 1 or not all(0 <= seed < 2**32 for seed in (args.seed, partition_seed)):
        parser.error("--nodes must be positive and seeds must be 32-bit unsigned integers")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive")
    if args.validation_per_label < 0 or args.calibration_per_label < 0:
        parser.error("Public subset sizes must be nonnegative")
    if (args.clinc_source is not None) != (args.task == "clinc150"):
        parser.error("--clinc-source is required for CLINC150 only")
    if args.task == "clinc150" and args.validation_per_label:
        parser.error("CLINC150 uses its official validation split")
    if args.task == "banking77" and args.calibration_per_label and not args.validation_per_label:
        parser.error("Calibration requires a separate validation split")

    dataset_id, revision = BENCHMARKS[args.task]
    if args.task == "clinc150":
        dataset = load_clinc150(args.clinc_source)
    else:
        dataset = load_dataset(dataset_id, revision=revision)
    test = dataset["test"]
    validation = None
    validation_overlap = 0
    if args.task == "clinc150":
        official_validation = dataset["validation"]
        test_keys = {text_key(text) for text in test["text"]}
        validation = official_validation.select([
            index for index, text in enumerate(official_validation["text"])
            if text_key(text) not in test_keys
        ])
        validation_overlap = len(official_validation) - len(validation)
    train, overlap, duplicates = clean_training_split(dataset["train"], test, validation)
    if args.nodes == 1:
        shards = [train]
    else:
        partitioner = DirichletPartitioner(
            num_partitions=args.nodes, partition_by="label",
            alpha=args.alpha, min_partition_size=64, seed=partition_seed,
        )
        partitioner.dataset = train
        shards = [partitioner.load_partition(rank) for rank in range(args.nodes)]

    calibration = None
    keys = set()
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
    if keys:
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
        "dataset": dataset_id,
        "dataset_revision": revision,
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
    if partition_seed != args.seed:
        metadata["partition_seed"] = partition_seed
    if args.task == "clinc150":
        metadata["source_sha256"] = CLINC150_SOURCE_SHA256
        metadata["removed_validation_test_overlaps"] = validation_overlap
        metadata["removed_train_holdout_overlaps"] = metadata.pop("removed_train_test_overlaps")
        metadata.pop("validation_per_label")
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

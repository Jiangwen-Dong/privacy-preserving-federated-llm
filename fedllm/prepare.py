"""Prepare isolated training shards from the public Banking77 benchmark."""

import argparse
import json
import math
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    if args.nodes < 1 or not 0 <= args.seed < 2**32:
        parser.error("--nodes must be positive and --seed must be a 32-bit unsigned integer")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive")

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    test = dataset["test"]
    train, overlap, duplicates = clean_training_split(dataset["train"], test)
    if args.nodes > 1:
        partitioner = DirichletPartitioner(
            num_partitions=args.nodes, partition_by="label",
            alpha=args.alpha, min_partition_size=64, seed=args.seed,
        )
        partitioner.dataset = train
    args.output.mkdir(parents=True, exist_ok=False)
    public = args.output / "public"
    public.mkdir()
    test.to_json(public / "test.jsonl", orient="records", lines=True)

    metadata = {
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "nodes": args.nodes,
        "seed": args.seed,
        "alpha": args.alpha,
        "removed_train_test_overlaps": overlap,
        "removed_train_duplicates": duplicates,
        "train_records": len(train),
        "test_records": len(test),
        "label_names": train.features["label"].names,
    }
    shard_sizes = []
    for rank in range(args.nodes):
        node = args.output / f"node-{rank}"
        node.mkdir()
        shard = train if args.nodes == 1 else partitioner.load_partition(rank)
        shard.to_json(node / "train.jsonl", orient="records", lines=True)
        shard_sizes.append(len(shard))
    (public / "benchmark.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({**metadata, "label_names": len(metadata["label_names"]), "shard_sizes": shard_sizes}))


if __name__ == "__main__":
    main()

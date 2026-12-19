"""Prepare controlled *public* routing partitions. Never reassign confidential records by label."""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from .data import BENCHMARKS, manifest_digest, read_benchmark, read_records
from .partition_audit import PUBLIC_SPLITS, audit_partition

TASKS = ("banking77", "clinc150")
KINDS = ("reference", "stratified", "blocks", "volume", "six")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def spread(rows, sizes, rng, *, blocks=False):
    """Assign contiguous random-order label groups, either proportionally or in blocks."""
    if not sizes or min(sizes) <= 0 or sum(sizes) != len(rows):
        raise ValueError("Partition sizes must exhaust the training pool")
    groups = {}
    for row in rows:
        groups.setdefault(row["label"], []).append(row)
    labels = sorted(groups)
    rng.shuffle(labels)
    ordered = []
    for label in labels:
        rng.shuffle(groups[label])
        ordered.extend(groups[label])
    shards = [[] for _ in sizes]
    total = len(ordered)
    for i, row in enumerate(ordered, 1):
        if blocks:
            site = next(j for j, shard in enumerate(shards) if len(shard) < sizes[j])
        else:
            # Largest cumulative deficit, in exact integer arithmetic.
            site = max(range(len(sizes)), key=lambda j: i * sizes[j] - total * len(shards[j]))
        shards[site].append(row)
    for shard in shards:
        rng.shuffle(shard)
    if list(map(len, shards)) != sizes:
        raise ValueError("Assignment missed its fixed capacities")
    return shards


def redistribute(shards, kind, seed):
    rng = random.Random(seed)
    sizes = list(map(len, shards))
    if kind == "reference":
        return shards
    if kind == "six":
        return [half for source, size in zip(shards, sizes, strict=True)
                for half in spread(source, [size // 2, size - size // 2], rng)]
    rows = [row for shard in shards for row in shard]
    if kind == "volume":
        total = len(rows)
        sizes = [total // 6, total // 3, total - total // 6 - total // 3]
    elif kind not in ("stratified", "blocks"):
        raise ValueError(f"Unknown distribution {kind}")
    return spread(rows, sizes, rng, blocks=kind == "blocks")


def pool_digest(shards):
    records = sorted((row["text"], row["label"]) for shard in shards for row in shard)
    return hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()


def validate_rows(rows, classes):
    if not rows or any(type(row["label"]) is not int or not 0 <= row["label"] < classes
                       or not isinstance(row["text"], str) or not row["text"].strip() for row in rows):
        raise ValueError("Invalid routing examples")


def prepare(source, destination, task, expected_audit, *, seed=42):
    benchmark = read_benchmark(source, task)
    reference = audit_partition(source)
    if (manifest_digest(reference) != expected_audit or benchmark["nodes"] != 3
            or benchmark["calibration_per_label"] != 10 or benchmark["seed"] != 42
            or benchmark["dataset"] != BENCHMARKS[task][0]):
        raise ValueError("Requires the reviewed three-site public calibration split")
    classes = len(benchmark["label_names"])
    shards = [read_records(source / f"node-{i}/train.jsonl", digest)
              for i, digest in enumerate(reference["shard_sha256"])]
    for shard in shards:
        validate_rows(shard, classes)
    for split in PUBLIC_SPLITS:
        rows = read_records(source / f"public/{split}.jsonl", reference["public_sha256"][split])
        validate_rows(rows, classes)
        if set(row["label"] for row in rows) != set(range(classes)):
            raise ValueError(f"Missing labels in {split}")
    identity = pool_digest(shards)
    destination.mkdir(parents=True, exist_ok=False)
    for kind in KINDS:
        directory = destination / kind
        public = directory / "public"
        public.mkdir(parents=True)
        for split in PUBLIC_SPLITS:
            shutil.copyfile(source / f"public/{split}.jsonl", public / f"{split}.jsonl")
        partitions = redistribute(shards, kind, seed)
        updated = dict(benchmark)
        if kind != "reference":
            updated.update(nodes=len(partitions), shard_sizes=list(map(len, partitions)),
                           partition_kind=kind, partition_seed=seed, alpha=None)
        write_json(public / "benchmark.json", updated)
        for site, rows in enumerate(partitions):
            path = directory / f"node-{site}/train.jsonl"
            path.parent.mkdir()
            if kind == "reference":
                shutil.copyfile(source / f"node-{site}/train.jsonl", path)
            else:
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        audit = audit_partition(directory, source)
        if kind == "reference" and audit != reference:
            raise ValueError("Reference bytes changed")
        reloaded = [read_records(directory / f"node-{i}/train.jsonl", digest)
                    for i, digest in enumerate(audit["shard_sha256"])]
        if pool_digest(reloaded) != identity:
            raise ValueError("Repartitioning changed training examples or labels")
        write_json(directory / "audit.json", audit)
        print(json.dumps({"task": task, "kind": kind, "pool_sha256": identity,
                          "audit_sha256": manifest_digest(audit),
                          **{k: audit[k] for k in ("shard_sizes", "intents_per_site", "pairwise_total_variation")}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--expected-audit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.task, args.expected_audit)


if __name__ == "__main__":
    main()

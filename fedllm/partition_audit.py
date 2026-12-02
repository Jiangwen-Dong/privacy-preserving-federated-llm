"""Verify prepared public intent benchmark shards and summarize label skew."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .data import read_benchmark
from .prepare import text_key

PUBLIC_SPLITS = ("calibration", "validation", "test")


def audit_partition(root, reference=None):
    benchmark = read_benchmark(root)
    if benchmark.get("partition_kind") == "company_time":
        from .cfpb import audit_company_files

        if reference is not None:
            raise ValueError("Company sites use a fixed temporal partition")
        return audit_company_files(root)
    classes = len(benchmark["label_names"])
    sizes = benchmark["shard_sizes"]
    if len(sizes) != benchmark["nodes"]:
        raise ValueError("Manifest has the wrong number of shards")
    raw_public = {split: (root / f"public/{split}.jsonl").read_bytes() for split in PUBLIC_SPLITS}
    public_hashes = {split: hashlib.sha256(payload).hexdigest() for split, payload in raw_public.items()}
    if public_hashes["calibration"] != benchmark["calibration_sha256"]:
        raise ValueError("Public calibration checksum differs from its manifest")
    if reference is not None:
        for split, payload in raw_public.items():
            if payload != (reference / f"public/{split}.jsonl").read_bytes():
                raise ValueError(f"Public {split} split differs from the reference")

    keysets = {}
    counts = []
    shard_hashes = []
    for rank, size in enumerate(sizes):
        payload = (root / f"node-{rank}/train.jsonl").read_bytes()
        rows = [json.loads(row) for row in payload.splitlines()]
        keys = {text_key(row["text"]) for row in rows}
        if not rows or len(keys) != len(rows) or len(rows) != size:
            raise ValueError(f"Unexpected count or duplicate training text at site {rank}")
        shard_hashes.append(hashlib.sha256(payload).hexdigest())
        histogram = Counter(row["label"] for row in rows)
        if not histogram.keys() <= set(range(classes)):
            raise ValueError(f"Unknown labels at site {rank}")
        counts.append([histogram[label] for label in range(classes)])
        keysets[f"node-{rank}"] = keys
    for split, payload in raw_public.items():
        rows = [json.loads(row) for row in payload.splitlines()]
        if len(rows) != benchmark[f"{split}_records"]:
            raise ValueError(f"Unexpected count for the public {split} split")
        keysets[split] = {text_key(row["text"]) for row in rows}
    for first, second in combinations(keysets, 2):
        if not keysets[first].isdisjoint(keysets[second]):
            raise ValueError(f"Normalized text overlaps between {first} and {second}")

    distances = {
        f"{a}-{b}": sum(abs(x / sizes[a] - y / sizes[b]) for x, y in zip(counts[a], counts[b], strict=True)) / 2
        for a, b in combinations(range(len(sizes)), 2)
    }
    return {
        "partition_seed": benchmark.get("partition_seed", benchmark["seed"]),
        "alpha": benchmark["alpha"],
        "shard_sizes": sizes,
        "shard_sha256": shard_hashes,
        "intents_per_site": [sum(count > 0 for count in site) for site in counts],
        "pairwise_total_variation": distances,
        "public_sha256": public_hashes,
        "label_counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_partition(args.data_dir, args.reference), indent=2))


if __name__ == "__main__":
    main()

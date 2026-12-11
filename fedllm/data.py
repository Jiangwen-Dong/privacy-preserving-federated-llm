"""Load one client's prepared benchmark shard and the public holdout."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from .cfpb import ARCHIVE_SHA256

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_REVISIONS = {
    MODEL_ID: MODEL_REVISION,
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
DATASET_ID = "PolyAI/banking77"
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
CLINC150_ID = "clinc/oos-eval"
CLINC150_REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
BENCHMARKS = {
    "cfpb": ("CFPB/CCDB-2024-Apr-Jul", ARCHIVE_SHA256),
    "banking77": (DATASET_ID, DATASET_REVISION),
    "clinc150": (CLINC150_ID, CLINC150_REVISION),
}


@dataclass
class TaskData:
    train: TensorDataset
    test: TensorDataset
    label_names: list[str]
    pad_token_id: int
    benchmark: dict | None = None


def manifest_digest(manifest):
    """Hash the JSON contents independently of formatting and key order."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def read_benchmark(root, task=None):
    benchmark = json.loads((root / "public/benchmark.json").read_text(encoding="utf-8"))
    identity = (benchmark.get("dataset", DATASET_ID), benchmark["dataset_revision"])
    allowed = BENCHMARKS.values() if task is None else (BENCHMARKS[task],)
    if identity not in allowed:
        raise ValueError("Prepared dataset identity or revision does not match this run")
    return benchmark


def read_records(path, expected_sha256=None):
    payload = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Dataset checksum mismatch at {path}")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    if not rows:
        raise ValueError(f"Empty split at {path}")
    return rows


def read_client_records(data_dir, rank, nodes, eval_split="test", *, task=None, partition_audit=None):
    root = Path(data_dir)
    benchmark = read_benchmark(root, task)
    if nodes is not None and benchmark["nodes"] != nodes:
        raise ValueError("Prepared node count does not match this run")
    if not 0 <= rank < benchmark["nodes"]:
        raise ValueError(f"Client {rank} is outside the prepared shard set")
    if eval_split not in {"test", "validation"}:
        raise ValueError(f"Unknown public evaluation split {eval_split}")

    shard_hash = eval_hash = None
    company_split = benchmark.get("partition_kind") == "company_time"
    if company_split and (partition_audit is None or manifest_digest(partition_audit) != benchmark["audit_sha256"]):
        raise ValueError("The CFPB benchmark requires its prepared company audit")
    if partition_audit is not None:
        audit = partition_audit
        if (audit["partition_seed"] != benchmark.get("partition_seed", benchmark["seed"])
                or audit["shard_sizes"] != benchmark["shard_sizes"]):
            raise ValueError("Partition audit does not match the benchmark")
        shard_hash = audit["shard_sha256"][rank]
        eval_hash = audit["site_split_sha256"][eval_split][rank] if company_split else audit["public_sha256"][eval_split]
        if not isinstance(shard_hash, str) or not isinstance(eval_hash, str):
            raise ValueError("Partition audit needs checksum strings for the shard and evaluation split")
    train = read_records(root / f"node-{rank}/train.jsonl", shard_hash)
    folder = f"node-{rank}" if company_split else "public"
    evaluation = read_records(root / folder / f"{eval_split}.jsonl", eval_hash)
    return train, evaluation, benchmark


def benchmark_tokenizer(model_id=MODEL_ID):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=MODEL_REVISIONS[model_id])
    tokenizer.padding_side = "right"
    return tokenizer


def encode_records(records, tokenizer, max_length):
    tokens = tokenizer(
        [row["text"] for row in records],
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return TensorDataset(
        tokens["input_ids"], tokens["attention_mask"],
        torch.tensor([row["label"] for row in records]),
    )


def encode_benchmark(train, evaluation, benchmark, max_length, *, model_id=MODEL_ID):
    tokenizer = benchmark_tokenizer(model_id)
    return TaskData(
        encode_records(train, tokenizer, max_length),
        encode_records(evaluation, tokenizer, max_length),
        benchmark["label_names"],
        tokenizer.pad_token_id,
        benchmark,
    )


def load_client_data(data_dir, rank, nodes, max_length, eval_split, *, task, partition_audit=None, model_id=MODEL_ID):
    train, evaluation, benchmark = read_client_records(data_dir, rank, nodes, eval_split, task=task,
                                                       partition_audit=partition_audit)
    return encode_benchmark(train, evaluation, benchmark, max_length, model_id=model_id)


def load_public_calibration(data_dir, max_length, *, model_id=MODEL_ID):
    root = Path(data_dir)
    benchmark = read_benchmark(root)
    if not benchmark.get("calibration_records"):
        raise ValueError("Prepare the benchmark with a disjoint public calibration split")
    calibration = read_records(root / "public/calibration.jsonl", benchmark["calibration_sha256"])
    validation = read_records(root / "public/validation.jsonl", benchmark.get("validation_sha256"))
    return encode_benchmark(calibration, validation, benchmark, max_length, model_id=model_id)


def synthetic_data(rank, seed, max_length):
    train_rng = torch.Generator().manual_seed(seed + rank)
    test_rng = torch.Generator().manual_seed(seed)
    class_weights = torch.ones(3)
    class_weights[rank % 3] = 8
    train_labels = torch.multinomial(class_weights, 96, replacement=True, generator=train_rng)
    test_labels = torch.arange(60) % 3

    def encode(labels, rng):
        ids = torch.randint(8, 64, (len(labels), min(max_length, 8)), generator=rng)
        ids[:, 0] = labels + 1
        return TensorDataset(ids, torch.ones_like(ids), labels)

    return TaskData(
        encode(train_labels, train_rng),
        encode(test_labels, test_rng),
        ["one", "two", "three"],
        0,
    )

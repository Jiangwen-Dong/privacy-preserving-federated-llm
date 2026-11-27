"""Load one client's prepared benchmark shard and the public holdout."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATASET_ID = "PolyAI/banking77"
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"


@dataclass
class TaskData:
    train: TensorDataset
    test: TensorDataset
    label_names: list[str]
    pad_token_id: int
    benchmark: dict | None = None


def read_client_records(data_dir, rank, nodes, eval_split="test"):
    root = Path(data_dir)
    benchmark = json.loads((root / "public/benchmark.json").read_text(encoding="utf-8"))
    if benchmark["dataset_revision"] != DATASET_REVISION or (
        nodes is not None and benchmark["nodes"] != nodes
    ):
        raise ValueError("Prepared Banking77 revision or node count does not match this run")
    if not 0 <= rank < benchmark["nodes"]:
        raise ValueError(f"Client {rank} is outside the prepared shard set")
    if eval_split not in {"test", "validation"}:
        raise ValueError(f"Unknown public evaluation split {eval_split}")

    def read_jsonl(path):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError(f"Empty split at {path}")
        return rows

    train = read_jsonl(root / f"node-{rank}/train.jsonl")
    evaluation = read_jsonl(root / "public" / f"{eval_split}.jsonl")
    return train, evaluation, benchmark


def load_banking77(data_dir, rank, nodes, max_length, eval_split="test"):
    from transformers import AutoTokenizer

    train, evaluation, benchmark = read_client_records(data_dir, rank, nodes, eval_split)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "right"

    def encode(split):
        tokens = tokenizer(
            [row["text"] for row in split],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return TensorDataset(
            tokens["input_ids"],
            tokens["attention_mask"],
            torch.tensor([row["label"] for row in split]),
        )

    return TaskData(
        encode(train),
        encode(evaluation),
        benchmark["label_names"],
        tokenizer.pad_token_id,
        benchmark,
    )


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

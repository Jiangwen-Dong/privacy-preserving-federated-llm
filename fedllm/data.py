"""Public benchmark data and fixed label-skewed client partitions."""

from dataclasses import dataclass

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


def load_banking77(rank, nodes, seed, alpha, max_length, batch_size):
    from datasets import load_dataset
    from flwr_datasets.partitioner import DirichletPartitioner
    from transformers import AutoTokenizer

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    train = dataset["train"]
    if batch_size * nodes > len(train):
        raise ValueError("Each node needs at least one full training batch")
    if nodes > 1:
        partitioner = DirichletPartitioner(
            num_partitions=nodes,
            partition_by="label",
            alpha=alpha,
            min_partition_size=batch_size,
            seed=seed,
        )
        partitioner.dataset = train
        train = partitioner.load_partition(rank)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "right"

    def encode(split):
        tokens = tokenizer(
            split["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return TensorDataset(
            tokens["input_ids"], tokens["attention_mask"], torch.tensor(split["label"])
        )

    return TaskData(
        encode(train),
        encode(dataset["test"]),
        dataset["train"].features["label"].names,
        tokenizer.pad_token_id,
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

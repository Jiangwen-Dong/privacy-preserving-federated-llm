"""Cache frozen Qwen features inside each public or client data boundary."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .data import (
    MODEL_REVISION, banking77_tokenizer, encode_records, read_benchmark, read_records,
)
from .model import build_model, logits
from .public_head import initialize_public_head
from .residual_head import check_identity, public_basis

MAX_LENGTH = 64
PCA_RANK = 128


@torch.inference_mode()
def extract_features(model, dataset, device, batch_size):
    """Use the classifier's actual pooled logits and corresponding token features."""
    captured = None

    def capture(_module, inputs):
        nonlocal captured
        captured = inputs[0]

    model.eval()
    features = []
    starting_logits = []
    targets = []
    base = model.get_base_model()
    with base.score.register_forward_pre_hook(capture):
        for start in range(0, len(dataset), batch_size):
            ids, mask, labels = dataset[start : start + batch_size]
            captured = None
            scores = logits(model, ids, mask, device)
            if captured is None or captured.shape[:2] != ids.shape:
                raise RuntimeError("The Qwen classifier did not expose token features")
            positions = torch.arange(ids.shape[1])
            last = (positions * ids.ne(base.config.pad_token_id)).argmax(dim=1).to(device)
            pooled = captured[torch.arange(len(ids), device=device), last]
            features.append(pooled.float().cpu())
            starting_logits.append(scores.cpu())
            targets.append(labels)
    return {
        "features": torch.cat(features),
        "logits": torch.cat(starting_logits),
        "labels": torch.cat(targets),
    }


def create_cache(args, device):
    benchmark = read_benchmark(args.data_dir)
    tokenizer = banking77_tokenizer()
    public = args.data_dir / "public"
    torch.manual_seed(42)
    data = SimpleNamespace(
        label_names=benchmark["label_names"], pad_token_id=tokenizer.pad_token_id,
        benchmark=benchmark,
    )
    model = build_model("banking77", data, device)
    digest = initialize_public_head(model, data, args.public_head, MAX_LENGTH, freeze=True)
    model.requires_grad_(False)
    model.eval()
    provenance = {
        "model_revision": MODEL_REVISION,
        "public_head_sha256": digest,
        "benchmark": benchmark,
        "max_length": MAX_LENGTH,
        "feature_precision": "bf16" if device.type == "cuda" else "fp32",
    }
    start = perf_counter()

    def extract(rows):
        dataset = encode_records(rows, tokenizer, MAX_LENGTH)
        return extract_features(model, dataset, device, args.batch_size)

    if args.part == "client":
        client = args.client_id
        if not 0 <= client < benchmark["nodes"]:
            raise ValueError("Invalid client for this benchmark")
        rows = read_records(args.data_dir / f"node-{client}/train.jsonl")
        if len(rows) != benchmark["shard_sizes"][client]:
            raise ValueError("Client size disagrees with the prepared benchmark")
        tensors = extract(rows)
        destination = args.output / f"node-{client}"
        destination.mkdir(parents=True, exist_ok=False, mode=0o700)
        save_file(tensors, destination / "train.safetensors")
        metadata = {**provenance, "client": client, "rows": len(rows)}
    elif args.part == "public":
        calibration = extract(read_records(
            public / "calibration.jsonl", benchmark["calibration_sha256"]
        ))["features"]
        validation = extract(read_records(public / "validation.jsonl"))
        if min(calibration.shape) < PCA_RANK:
            raise ValueError("Public calibration matrix is too small for PCA-128")
        center = calibration.mean(dim=0)
        _, _, vectors = torch.linalg.svd(calibration - center, full_matrices=False)
        destination = args.output / "public"
        destination.mkdir(parents=True, exist_ok=False)
        basis = destination / "basis.safetensors"
        save_file({"mean": center, "pca128": vectors[:PCA_RANK].T.contiguous()}, basis)
        save_file(validation, destination / "validation.safetensors")
        metadata = {
            **provenance,
            "rows": len(validation["labels"]),
            "basis_sha256": hashlib.sha256(basis.read_bytes()).hexdigest(),
        }
    elif args.part == "prototypes":
        prior, center, _ = public_basis(args.output, "full")
        check_identity(prior, provenance)
        calibration = extract(read_records(
            public / "calibration.jsonl", benchmark["calibration_sha256"]
        ))
        features = F.normalize(calibration["features"] - center, dim=1)
        labels = calibration["labels"]
        classes = len(data.label_names)
        if (torch.bincount(labels, minlength=classes) == 0).any():
            raise ValueError("Public calibration must cover each prototype class")
        sums = torch.zeros(classes, features.shape[1]).index_add_(0, labels, features)
        destination = args.output / "prototypes"
        destination.mkdir(parents=True, exist_ok=False)
        path = destination / "prototypes.safetensors"
        save_file({"vectors": F.normalize(sums, dim=1).T.contiguous()}, path)
        metadata = {
            **provenance, "rows": len(labels), "source_basis_sha256": prior["basis_sha256"],
            "prototype_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    else:
        destination = args.output / "official-test"
        prior = json.loads((args.output / "public/metadata.json").read_text())
        if any(prior[key] != value for key, value in provenance.items()):
            raise ValueError("Official test uses a different public feature extractor")
        tensors = extract(read_records(public / "test.jsonl"))
        destination.mkdir(parents=True, exist_ok=False)
        save_file(tensors, destination / "test.safetensors")
        metadata = {**provenance, "rows": len(tensors["labels"])}

    metadata["cache_seconds"] = perf_counter() - start
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({
        "part": args.part, "client": args.client_id, "rows": metadata["rows"],
        "seconds": metadata["cache_seconds"], "device": str(device),
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--public-head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=("public", "client", "prototypes", "test"), required=True)
    parser.add_argument("--client-id", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if (args.part == "client") != (args.client_id is not None):
        parser.error("Provide --client-id for the client part only")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("Feature extraction requires CUDA with bfloat16 support or --device cpu")
    create_cache(args, torch.device(args.device))


if __name__ == "__main__":
    main()

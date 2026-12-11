"""Fit and share an intent head using public calibration data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors.torch import load, save_file

from .data import MODEL_ID, MODEL_REVISIONS, load_public_calibration
from .model import build_model, evaluate, logits

HEAD_FILENAME = "intent-head.safetensors"
REPORT_FILENAME = "calibration.json"


def head_weight(model):
    return model.get_base_model().score.modules_to_save["default"].weight


def provenance(data, max_length, *, model_id=MODEL_ID):
    return {
        "model": model_id,
        "model_revision": MODEL_REVISIONS[model_id],
        "dataset_revision": data.benchmark["dataset_revision"],
        "calibration_sha256": data.benchmark["calibration_sha256"],
        "label_names": data.label_names,
        "max_length": max_length,
    }


@torch.no_grad()
def initialize_public_head(model, data, directory, max_length, *, freeze=False, head_only=False, model_id=MODEL_ID):
    root = Path(directory)
    manifest = json.loads((root / REPORT_FILENAME).read_text(encoding="utf-8"))
    if manifest["provenance"] != provenance(data, max_length, model_id=model_id):
        raise ValueError("Public intent head provenance does not match the model and prepared split")
    payload = (root / HEAD_FILENAME).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != manifest["head_sha256"]:
        raise ValueError("Public intent head checksum mismatch")
    weights = load(payload)
    target = head_weight(model)
    if set(weights) != {"weight"} or weights["weight"].shape != target.shape:
        raise ValueError("Public intent head shape does not match the classifier")
    tensor = weights["weight"]
    if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
        raise ValueError("Public intent head must contain finite float32 weights")
    target.copy_(tensor)
    if head_only:
        model.requires_grad_(False)
    target.requires_grad_(not freeze)
    return digest


def calibrate(args, device):
    torch.manual_seed(args.seed)
    model_id = getattr(args, "model", MODEL_ID)
    data = load_public_calibration(args.data_dir, args.max_length, model_id=model_id)
    model = build_model("intent", data, device, model_id=model_id)
    model.requires_grad_(False)
    weight = head_weight(model).requires_grad_(True)
    model.eval()
    validation_args = (data.test, len(data.label_names), device, args.batch_size, None, args.seed)
    initial = evaluate(model, *validation_args)
    optimizer = torch.optim.AdamW([weight], lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    start = perf_counter()
    for _ in range(args.epochs):
        for batch in torch.randperm(len(data.train), generator=generator).split(args.batch_size):
            ids, mask, labels = data.train[batch]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(model, ids, mask, device), labels.to(device))
            loss.backward()
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    calibrated = evaluate(model, *validation_args)

    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / HEAD_FILENAME
    save_file({"weight": weight.detach().cpu().contiguous()}, path)
    report = {
        "provenance": provenance(data, args.max_length, model_id=model_id),
        "head_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "calibration_examples": len(data.train),
        "training": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                     "seed": args.seed, "seconds": elapsed},
        "initial_validation": initial,
        "calibrated_validation": calibrated,
    }
    (args.output / REPORT_FILENAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL_ID)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1:
        parser.error("Epochs, batch size, and maximum length must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**32:
        parser.error("Learning rate and seed are out of range")
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("Calibration requires CUDA with bfloat16 support or --device cpu")
    calibrate(args, device)


if __name__ == "__main__":
    main()

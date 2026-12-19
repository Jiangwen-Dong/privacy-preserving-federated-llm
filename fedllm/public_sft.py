"""Fit a shared generative LoRA start using only the disjoint public calibration examples."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file, save_file

from .causal import RoutingCodec, build_generator, predict, routing_scores, supervised_losses
from .data import MODEL_ID, MODEL_REVISIONS, manifest_digest, read_benchmark, read_records
from .idle_run import check_devices
from .one_time import adapter_digest
from .routing_data import TASKS, write_json

RECIPE = dict(epochs=5, batch_size=16, lr=0.0003, seed=42, optimizer="AdamW", weight_decay=0.0)


def public_identity(codec, benchmark, audit):
    return {"codec_sha256": manifest_digest(codec.spec), "model": codec.spec["model"],
            "model_revision": codec.spec["model_revision"], "task": codec.spec["task"],
            "dataset_revision": benchmark["dataset_revision"], "recipe": RECIPE,
            "calibration_sha256": benchmark["calibration_sha256"],
            "validation_sha256": audit["public_sha256"]["validation"]}


def load_start(model, root, codec, benchmark, audit):
    report = json.loads((root / "calibration.json").read_text())
    if report["identity"] != public_identity(codec, benchmark, audit):
        raise ValueError("Public SFT provenance differs from the requested benchmark or model")
    weights = load_file(root / "adapter.safetensors")
    check_weights(model, weights)
    if report["adapter_sha256"] != adapter_digest(weights):
        raise ValueError("Public SFT adapter checksum mismatch")
    install_generator(model, weights)
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_B." in name)
    return report


def check_weights(model, weights):
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if weights.keys() != expected.keys():
        raise ValueError("Missing or unexpected adapter entries")
    for name, tensor in weights.items():
        if tensor.shape != expected[name].shape or tensor.dtype != torch.float32 or not tensor.isfinite().all():
            raise ValueError(f"Invalid tensor {name}")


@torch.no_grad()
def install_generator(model, weights):
    """These replicas are complete models, even when a Gloo process group is active.

    Copy the validated LoRA-only state directly. PEFT's general setter may import
    tensor-parallel helpers for any distributed job, even for independent clients.
    """
    check_weights(model, weights)
    for key, parameter in get_peft_model_state_dict(model, save_embedding_layers=False).items():
        parameter.copy_(weights[key])
    live = get_peft_model_state_dict(model, save_embedding_layers=False)
    if adapter_digest(live) != adapter_digest(weights):
        raise ValueError("Loaded adapter does not match the supplied state")


def calibrate(source, task, model_id, root):
    check_devices(1)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select a single idle BF16 GPU before calibration")
    device = torch.device("cuda", 0)
    torch.manual_seed(RECIPE["seed"])
    audit = json.loads((source / "audit.json").read_text())
    benchmark = read_benchmark(source, task)
    if audit["public_sha256"]["calibration"] != benchmark["calibration_sha256"]:
        raise ValueError("Calibration audit mismatch")
    codec = RoutingCodec(model_id, task, benchmark["label_names"])
    splits = [codec.encode(read_records(source / f"public/{name}.jsonl", audit["public_sha256"][name]))
              for name in ("calibration", "validation")]
    train, validation = splits
    if (len(train) != benchmark["calibration_records"] or len(validation) != benchmark["validation_records"]
            or torch.bincount(train.tensors[-1], minlength=len(codec.answers)).tolist() != [10] * len(codec.answers)):
        raise ValueError("Expected a separate ten-shot public calibration split and full validation")
    root.mkdir(parents=True, exist_ok=False)
    model = build_generator(model_id, device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    generator = torch.Generator().manual_seed(RECIPE["seed"])
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for epoch in range(RECIPE["epochs"]):
        total = 0
        for batch in torch.randperm(len(train), generator=generator).split(RECIPE["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            ids, mask, targets, _ = train[batch]
            loss = supervised_losses(model, ids.to(device), mask.to(device), targets.to(device), codec.pad).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(batch)
        print(json.dumps({"public_epoch": epoch + 1, "public_loss": total / len(train),
                          "seconds": perf_counter() - start}), flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    weights = {key: value.detach().contiguous().cpu() for key, value in get_peft_model_state_dict(model).items()}
    check_weights(model, weights)
    save_file(weights, root / "adapter.safetensors")
    predicted = predict(model, codec, validation, device)
    scores = routing_scores(validation.tensors[-1], predicted, len(codec.answers))
    report = {"identity": public_identity(codec, benchmark, audit), "adapter_sha256": adapter_digest(weights),
              "calibration_records": len(train), "validation_records": len(validation),
              "trainable_parameters": sum(p.numel() for p in params), "seconds": elapsed,
              "peak_train_vram_bytes": peak, "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "validation": scores, "prediction_sha256": manifest_digest(predicted.tolist())}
    write_json(root / "validation.json", predicted.tolist())
    write_json(root / "calibration.json", report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL_ID)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    calibrate(args.reference, args.task, args.model, args.output)


if __name__ == "__main__":
    main()

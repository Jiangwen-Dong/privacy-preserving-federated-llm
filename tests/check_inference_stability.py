"""Replay verified public validation with higher precision, keeping each adapter fixed."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from fedllm.causal import predict
from fedllm.data import manifest_digest
from fedllm.idle_run import check_devices
from fedllm.one_time import adapter_digest
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_eval import score_predictions
from fedllm.routing_robustness import blended_state
from fedllm.routing_stress import load_reference


def differences(first, second, truth):
    if first.shape != second.shape or first.shape != truth.shape or truth.ndim != 1:
        raise ValueError("Expected paired decisions")
    return {"changed": int((first != second).sum()), "examples": len(truth),
            "lost": int(((first == truth) & (second != truth)).sum()),
            "gained": int(((first != truth) & (second == truth)).sum())}


def max_error(first, second):
    if first.keys() != second.keys():
        raise ValueError("Mismatched adapter layouts")
    differences = []
    for key, value in first.items():
        other = second[key]
        if value.dtype != other.dtype or value.shape != other.shape:
            raise ValueError("Unmatched parameter representations")
        error = float((value.double() - other.double()).abs().max())
        if not math.isfinite(error):
            raise ValueError("Non-finite perturbation")
        differences.append(error)
    return max(differences)


def variants(folder, original, public):
    from check_secagg import simulate
    from check_secagg_routing import CLIP_RANGE, offsets

    sites = [load_file(folder / f"node-{i}/local.safetensors") for i in range(3)]
    accurate = blended_state(sites, [1, 1, 1])
    vectors, restore = offsets(sites, public)
    mean, info = simulate(vectors, clipping_range=CLIP_RANGE, bits=20)
    if info["status"] != "mean" or info["contributors"] != 3:
        raise ValueError("Expected all sites in the compatibility fixture")
    secure = restore(mean)
    if max_error(accurate, original) > 1e-7 or max_error(secure, original) > 2 * CLIP_RANGE / 2**20 + 1e-7:
        raise ValueError("Unexpected numerical change")
    return {"fp64_mean": accurate, "flower20": secure}


def fp32_forward(model):
    """Retain the initial BF16 weight rounding and disable mixed-precision execution."""
    torch.set_float32_matmul_precision("highest")
    model.float()
    if any(p.dtype != torch.float32 for p in model.parameters()) or torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Expected FP32 parameters and TF32 disabled")

    def forward(**kwargs):
        with torch.autocast("cuda", enabled=False):
            result = model(**kwargs)
        if result.logits.dtype != torch.float32:
            raise ValueError("Logits should be FP32")
        return result

    return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gpu = check_devices(1)
    root, task, run = args.root, args.task, args.run_id
    evaluator, variant, digest = load_reference(root, task, "0.5B", run)
    is_public = run == "public"
    folder = root / "baseline" / variant if is_public else root / "campaign" / run
    receipt = json.loads((folder / "verified.json").read_text())
    if not is_public and receipt["status"] != "verified":
        raise ValueError("Unverified checkpoint")
    primary = evaluator.start if is_public else load_file(folder / "node-0/adapter/adapter_model.safetensors")
    if digest != adapter_digest(primary) or digest != receipt.get("adapter_sha256", receipt.get("public_adapter_sha256")):
        raise ValueError("Adapter differs from the verified weights")
    states = {"stored": primary}
    if not is_public and receipt["trial"]["mode"] == "one-time":
        states.update(variants(folder, primary, evaluator.start))
    result = {"run_id": run, "task": task, "variant": variant, "gpu_uuids": gpu,
              "adapter_sha256": digest, "original_weight_rounding": "BF16", "batch": 32,
              "states": {k: {"sha256": adapter_digest(v), "max_error": max_error(primary, v)}
                         for k, v in states.items()}}
    labels = evaluator.validation.tensors[-1]
    predictions = {}
    for mode in ("bf16", "fp32"):
        forward = evaluator.model if mode == "bf16" else fp32_forward(evaluator.model)
        results = {}
        for name, weights in states.items():
            evaluator.install(weights)
            # One warmup batch per path. Loading, casting and adapter installation are untimed.
            warmup = torch.utils.data.TensorDataset(*evaluator.validation[:32])
            predict(forward, evaluator.codec, warmup, evaluator.device)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            values = predict(forward, evaluator.codec, evaluator.validation, evaluator.device)
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            scores = score_predictions(labels, values, evaluator.audit, evaluator.audit)
            if mode == "bf16" and name == "stored" and scores != receipt["scores"]["raw"]:
                raise ValueError("Original predictions failed to replay")
            predictions[mode, name] = values
            results[name] = {"scores": scores, "seconds": elapsed, "peak_bytes": torch.cuda.max_memory_allocated(),
                             "vs_stored": differences(predictions[mode, "stored"], values, labels)}
        result[mode] = results
    result["precision_difference"] = differences(predictions["bf16", "stored"], predictions["fp32", "stored"], labels)
    if manifest_digest(predictions["bf16", "stored"].tolist()) != receipt["scores"]["raw"]["prediction_sha256"]:
        raise ValueError("Replayed decisions changed")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "fp32.json", predictions["fp32", "stored"].tolist())
    write_json(args.output / "verified.json", result)
    print(json.dumps({"run": run, "task": task, "precision_difference": result["precision_difference"],
                      "fp32_seconds": result["fp32"]["stored"]["seconds"]}))


if __name__ == "__main__":
    main()

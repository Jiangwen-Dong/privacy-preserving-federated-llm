"""Run real LoRA gradient and rollout checks on public calibration examples only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from fedllm.causal import RoutingCodec, build_generator, supervised_losses
from fedllm.data import read_benchmark, read_records
from fedllm.idle_run import check_devices
from fedllm.privacy import PrivacyLedger
from fedllm.prompt_dp import AdapterSpace, PromptGradients, private_step, trainable_linears
from fedllm.public_sft import load_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=("0.5B", "1.5B"))
    args = parser.parse_args()
    physical = check_devices(1)
    task = "banking77"
    reference = args.root / "data" / task / "reference"
    benchmark = read_benchmark(reference, task)
    audit = json.loads((reference / "audit.json").read_text())
    model_id = f"Qwen/Qwen2.5-{args.size}-Instruct"
    device = torch.device("cuda")
    codec = RoutingCodec(model_id, task, benchmark["label_names"])
    public = codec.encode(read_records(reference / "public/calibration.jsonl", benchmark["calibration_sha256"]))
    model = build_generator(model_id, device)
    load_start(model, args.root / "warm" / f"{task}-{args.size}", codec, benchmark, audit)
    layers = trainable_linears(model)
    prompt, mask, targets = (t[:3].to(device) for t in public.tensors[:3])
    with PromptGradients(layers, 3) as captured:
        supervised_losses(model, prompt, mask, targets, codec.pad).sum().backward()
    serial = []
    for i in range(3):
        model.zero_grad(set_to_none=True)
        supervised_losses(model, prompt[i:i+1], mask[i:i+1], targets[i:i+1], codec.pad).sum().backward()
        serial.append(torch.cat([layer.weight.grad.flatten() for layer in layers]))
    expected = torch.stack(serial)
    cosine = torch.nn.functional.cosine_similarity(captured.records(), expected, dim=1)
    if not torch.isfinite(cosine).all() or cosine.min() < .97:
        raise ValueError(f"Large BF16 serial discrepancy {cosine.tolist()}")
    print(json.dumps({"model": model_id, "gpu": physical, "public_gradient_cosine": cosine.tolist()}))
    for objective, variant in (("sft", "full"), ("rloo", "full"), ("sft", "columns")):
        space = AdapterSpace(layers, variant)
        optimizer = torch.optim.AdamW(space.parameters, lr=0.0002, weight_decay=0.)
        ledger = PrivacyLedger(len(public), 128, 1., 1., 1e-5)
        noise_rng, rollout_rng = torch.Generator(device=device), torch.Generator(device=device)
        noise_rng.seed()
        rollout_rng.seed()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        private_step(model, space, public, optimizer, ledger, codec, objective, noise_rng, rollout_rng)
        torch.cuda.synchronize()
        if not space.vector().isfinite().all() or ledger.steps != 1:
            raise ValueError("Private step failed")
        print(json.dumps({"task": task, "public_calibration_only": True, "model": model_id,
                          "objective": objective, "space": variant, "coordinates": len(space.vector()),
                          "seconds": perf_counter() - start, "peak_bytes": torch.cuda.max_memory_allocated()}))


if __name__ == "__main__":
    main()

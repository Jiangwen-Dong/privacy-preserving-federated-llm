"""Run one federated client per torchrun rank."""

import argparse
import json
import math
import os
import random
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

from .aggregation import aggregate_update
from .data import (
    DATASET_ID,
    DATASET_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    load_banking77,
    synthetic_data,
)
from .model import build_model, evaluate, train_round
from .privacy import training_epsilon


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["local", "central", "ring"], default="ring")
    parser.add_argument("--task", choices=["banking77", "synthetic"], default="banking77")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--rounds", type=positive_int, default=10)
    parser.add_argument("--local-steps", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--eval-batch-size", type=positive_int, default=64)
    parser.add_argument("--eval-limit", type=positive_int)
    parser.add_argument("--max-length", type=positive_int, default=64)
    parser.add_argument("--alpha", type=positive_float, default=0.5)
    parser.add_argument("--lr", type=positive_float, default=5e-4)
    parser.add_argument("--clip", type=positive_float, default=1.0)
    parser.add_argument(
        "--noise-multiplier",
        type=positive_float,
        default=1.0,
        help="Gaussian standard deviation as a multiple of 2 × clip",
    )
    parser.add_argument("--delta", type=positive_float, default=1e-5)
    parser.add_argument("--no-dp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir")
    args = parser.parse_args()
    if args.delta >= 1:
        parser.error("--delta must be less than one")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2³² − 1")
    return args


@torch.no_grad()
def load_parameters(parameters, vector):
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.copy_(vector[offset:end].view_as(parameter))
        offset = end


def run(args, rank, nodes, device):
    torch.manual_seed(args.seed)
    if args.task == "banking77":
        data = load_banking77(rank, nodes, args.seed, args.alpha, args.max_length, args.batch_size)
    else:
        data = synthetic_data(rank, args.seed, args.max_length)
    if args.batch_size > len(data.train):
        raise ValueError("--batch-size exceeds the size of this client's training partition")

    output = None
    if args.run_dir:
        output = Path(args.run_dir) / f"node-{rank}"
        output.mkdir(parents=True, exist_ok=False)

    model = build_model(args.task, data, device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    if args.no_dp:
        sampler = random.Random(args.seed + rank)
        noise_rng = None
    else:
        sampler = random.SystemRandom()
        noise_rng = torch.Generator(device=device)
        noise_rng.seed()

    config = {
        **vars(args),
        "world_size": nodes,
        "node": rank,
        "train_examples": len(data.train),
        "trainable_parameters": sum(param.numel() for param in parameters),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
    }
    if args.task == "banking77":
        config.update(
            model=MODEL_ID,
            model_revision=MODEL_REVISION,
            dataset=DATASET_ID,
            dataset_revision=DATASET_REVISION,
        )
    print(json.dumps({"event": "config", **config}), flush=True)
    if nodes > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rounds = []
    run_start = perf_counter()

    for round_no in range(1, args.rounds + 1):
        step_start = perf_counter()
        if args.mode != "local":
            start_vector = parameters_to_vector(parameters).detach()
        train_round(model, parameters, data.train, args, device, sampler, noise_rng)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        trained = perf_counter()

        payload_bytes = 0
        if args.mode != "local":
            update = (parameters_to_vector(parameters).detach() - start_vector).cpu()
            average, payload_bytes = aggregate_update(update, args.mode, rank, nodes)
            load_parameters(parameters, start_vector + average.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finished = perf_counter()
        metrics = {
            "round": round_no,
            "train_s": trained - step_start,
            "aggregation_s": finished - trained,
            "round_s": finished - step_start,
            "sent_payload_bytes": payload_bytes,
            "received_payload_bytes": payload_bytes,
        }
        rounds.append(metrics)
        print(json.dumps({"event": "round", "node": rank, **metrics}), flush=True)

    total_train_s = perf_counter() - run_start
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    heldout = evaluate(
        model, data.test, len(data.label_names), device,
        args.eval_batch_size, args.eval_limit, args.seed,
    )
    epsilon = None if args.no_dp else training_epsilon(
        len(data.train), args.batch_size, args.noise_multiplier,
        args.rounds * args.local_steps, args.delta,
    )
    summary = {
        **heldout,
        "total_train_s": total_train_s,
        "peak_train_vram_bytes": peak_vram_bytes,
        "epsilon": epsilon,
        "delta": None if args.no_dp else args.delta,
    }
    means = torch.tensor([heldout["accuracy"], heldout["macro_f1"]], dtype=torch.float64)
    maximums = torch.tensor([total_train_s, epsilon or 0], dtype=torch.float64)
    if nodes > 1:
        dist.all_reduce(means, op=dist.ReduceOp.SUM)
        dist.all_reduce(maximums, op=dist.ReduceOp.MAX)
    summary.update(
        mean_accuracy=means[0].item() / nodes,
        mean_macro_f1=means[1].item() / nodes,
        max_train_s=maximums[0].item(),
        max_epsilon=None if args.no_dp else maximums[1].item(),
    )
    print(json.dumps({"event": "summary", "node": rank, **summary}), flush=True)
    if output is not None:
        model.save_pretrained(output / "adapter", save_embedding_layers=False)
        (output / "metrics.json").write_text(
            json.dumps({"config": config, "rounds": rounds, "summary": summary}, indent=2) + "\n",
            encoding="utf-8",
        )


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    nodes = int(os.environ.get("WORLD_SIZE", "1"))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu.")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("This CUDA experiment requires bfloat16 support.")
    else:
        device = torch.device("cpu")

    if nodes == 1 and args.mode != "local":
        raise SystemExit("Ring and central modes require torchrun with at least two ranks.")
    if nodes > 1:
        dist.init_process_group("gloo", timeout=timedelta(minutes=15))
    try:
        run(args, rank, nodes, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

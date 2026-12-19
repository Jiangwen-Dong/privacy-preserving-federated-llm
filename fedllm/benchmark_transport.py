"""Compare central and ring aggregation on identical public FP32 vectors."""

import argparse
import json
import math
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from time import perf_counter, sleep

import torch
import torch.distributed as dist

from .aggregation import aggregate_update

UPDATE_SIZES = {"logit-diagonal": 154, "pca128": 9856, "full-head": 68992, "warm-lora": 609664}
CLINC150_UPDATE_SIZES = {"clinc150-head": 134400, "clinc150-rank8": 675072}
ROUTING_SIZES = {"routing-columns": 384, "routing-small": 196608, "routing-large": 401408}
ALL_SIZES = UPDATE_SIZES | CLINC150_UPDATE_SIZES | ROUTING_SIZES


def measure(args):
    rank, nodes = dist.get_rank(), dist.get_world_size()
    if nodes < 2:
        raise ValueError("The transport benchmark needs at least two ranks")
    result = {"transport": "Gloo TCP", "ranks": nodes, "warmup": args.warmup,
              "repeats": args.repeats, "straggler_ms": args.straggler_ms, "sizes": {}}
    tag = 1
    for variant in args.sizes:
        dimension = ALL_SIZES[variant]
        generator = torch.Generator().manual_seed(42)
        updates = torch.randn(nodes, dimension, generator=generator)
        expected = updates.mean(dim=0)
        latency = {"central": [], "ring": []}
        if args.include_chunked_ring:
            latency["chunked-ring"] = []
        orders = list(permutations(latency))
        payloads = {}
        for step in range(args.warmup + args.repeats):
            modes = orders[step % len(orders)]
            for mode in modes:
                dist.barrier()
                start = perf_counter()
                if rank == nodes - 1 and args.straggler_ms:
                    sleep(args.straggler_ms / 1000)
                output, sent = aggregate_update(updates[rank].clone(), mode, rank, nodes, tag)
                elapsed = perf_counter() - start
                tag += 1
                timing = torch.tensor(elapsed, dtype=torch.float64)
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                if step in (0, args.warmup + args.repeats - 1):
                    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
                if step == 0:
                    aggregate_bytes = torch.tensor(sent, dtype=torch.int64)
                    dist.all_reduce(aggregate_bytes)
                    busiest = torch.tensor(sent, dtype=torch.int64)
                    dist.all_reduce(busiest, op=dist.ReduceOp.MAX)
                    payloads[mode] = {"sent_payload_bytes_per_round": aggregate_bytes.item(),
                                      "busiest_rank_payload_bytes_per_round": busiest.item()}
                if step >= args.warmup:
                    latency[mode].append(timing.item() * 1000)
        sizes = {"fp32_parameters": dimension}
        for mode in latency:
            timings = torch.tensor(latency[mode], dtype=torch.float64)
            sizes[mode] = {
                "median_max_ms": timings.quantile(0.5).item(),
                "p95_max_ms": timings.quantile(0.95).item(),
                **payloads[mode],
            }
        result["sizes"][variant] = sizes
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--sizes", nargs="+", choices=ALL_SIZES, default=list(UPDATE_SIZES))
    parser.add_argument("--include-chunked-ring", action="store_true",
                        help="Also benchmark reduce-scatter/all-gather with counterbalanced order.")
    parser.add_argument("--straggler-ms", type=float, default=0,
                        help="Delay the last rank before aggregation by this many milliseconds.")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 2:
        parser.error("Use nonnegative warmup and at least two repetitions")
    if not math.isfinite(args.straggler_ms) or args.straggler_ms < 0:
        parser.error("Use a finite nonnegative straggler delay")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    try:
        measure(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

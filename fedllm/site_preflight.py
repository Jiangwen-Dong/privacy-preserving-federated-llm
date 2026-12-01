"""Exercise synthetic three-site aggregation, abort and retry bookkeeping."""

import argparse
import hashlib
import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter, sleep

import torch
import torch.distributed as dist

from .aggregation import aggregate_update, require_same_fingerprint
from .privacy import PrivacyLedger


def check_site_directory(root, rank):
    site = root / f"site-{rank}"
    fixtures = sorted(path.name for path in site.glob("node-*.json"))
    if fixtures != [f"node-{rank}.json"]:
        raise ValueError(f"Site {rank} needs exactly its own synthetic fixture under {site}")
    with (site / fixtures[0]).open(encoding="utf-8") as path:
        if json.load(path) != {"synthetic": True, "rank": rank}:
            raise ValueError(f"Invalid synthetic site fixture for rank {rank}")


def probe(args):
    rank, nodes = dist.get_rank(), dist.get_world_size()
    if nodes != 3:
        raise ValueError("Preflight requires exactly three participating sites")
    check_site_directory(args.site_root, rank)
    shared = json.dumps({"run_id": args.run_id, "world_size": nodes, "delay_ms": args.delay_ms})
    require_same_fingerprint(hashlib.sha256(shared.encode()).digest())

    # This ledger illustrates accounting for synthetic events under a fixed mechanism.
    ledger = PrivacyLedger(4096, 128, 1.0, 1.0, 1e-5)
    exposed = {}
    committed = set()
    events = []
    for attempt, release in enumerate((1, 2, 2, 2, 3), start=1):
        generator = torch.Generator().manual_seed(100 + release)
        vectors = torch.randn(nodes, 128, generator=generator)
        update = vectors[rank]
        fingerprint = hashlib.sha256(update.numpy().tobytes()).hexdigest()
        previous = exposed.get(release)
        if previous is not None and previous != fingerprint:
            raise ValueError("A synthetic release ID was reused with different contents")
        dist.barrier()
        started = perf_counter()
        if attempt == 1 and rank == nodes - 1:
            sleep(args.delay_ms / 1000)
        result, sent_bytes = aggregate_update(update, "ring", rank, nodes, attempt)
        torch.testing.assert_close(result, vectors.mean(dim=0), rtol=1e-6, atol=1e-7)
        exposed[release] = fingerprint
        vote = torch.tensor(int(attempt != 2 or rank != nodes - 1))
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        if not vote.item():
            status = "aborted_after_exposure"
        elif release in committed:
            status = "duplicate"
        else:
            committed.add(release)
            status = "committed"
        events.append({"attempt": attempt, "release": release, "status": status,
                       "new_exposure": previous is None, "steps": len(exposed),
                       "epsilon": ledger.epsilon_after(len(exposed)), "payload_bytes": sent_bytes,
                       "elapsed_ms": (perf_counter() - started) * 1000})
    expected = [("committed", 1), ("aborted_after_exposure", 2), ("committed", 2),
                ("duplicate", 2), ("committed", 3)]
    if [(event["status"], event["steps"]) for event in events] != expected:
        raise ValueError("Unexpected commit or release accounting in the synthetic preflight")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"site-{rank}.json").open("x", encoding="utf-8") as path:
        json.dump({"run_id": args.run_id, "rank": rank, "transport": "Gloo TCP", "synthetic": True,
                   "fixture_scope": "assigned_site_directory", "delta": ledger.delta,
                   "events": events}, path, indent=2)
        path.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--delay-ms", type=int, default=20)
    args = parser.parse_args()
    if not 0 <= args.delay_ms <= 5000:
        parser.error("Synthetic delay must be between 0 and 5000 milliseconds")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        probe(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

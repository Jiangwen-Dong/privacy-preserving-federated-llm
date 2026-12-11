"""Run and verify the three-site public CLINC150 demonstration."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from .clinc_confirmation import RECIPE
from .data import MODEL_ID, MODEL_REVISIONS
from .partition_audit import audit_partition
from .release_journal import reconcile
from .residual_head import calibrate_noise
from .utility_study import DELTA, choose_cards, run_trial


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    root = args.output.resolve()
    journal_root = (args.journal_dir or root / "journals").resolve()
    journal_paths = [journal_root / f"node-{rank}.sqlite3" for rank in range(3)]
    enroll = not any(path.exists() for path in journal_paths)
    if not enroll and not all(path.is_file() for path in journal_paths):
        raise ValueError("The enrolled journal directory must contain all three site journals")
    audit = json.loads(args.partition_audit.read_text(encoding="utf-8"))
    if audit != audit_partition(args.data_dir) or len(audit["shard_sizes"]) != 3:
        raise ValueError("The CLINC150 data must match the three-site partition audit")
    steps = RECIPE["rounds"] * RECIPE["local_steps"]
    sigma = calibrate_noise(audit["shard_sizes"], RECIPE["batch_size"], steps, 2, DELTA)
    previous = [None] * 3 if enroll else [reconcile(path) for path in journal_paths]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    try:
        devices = choose_cards(3)
        trial = run_trial(
            args.data_dir, root, args.run_id, mode=args.mode, task="clinc150", nodes=3,
            batch=RECIPE["batch_size"], steps=RECIPE["local_steps"], lr=RECIPE["lr"],
            clip=RECIPE["clip"], max_length=RECIPE["max_length"], seed=args.seed,
            sigma=sigma, devices=devices, public_head=args.public_head,
            partition_audit=args.partition_audit, release_journal=journal_root,
            cumulative_cap=args.cumulative_cap, init_journal=enroll, model_id=args.model,
        )
        # Keep replay on one of the same GPUs without importing CUDA into the launcher.
        replay_command = [
            sys.executable, "-m", "fedllm.lora_evaluate", "--run-dir", str(root / args.run_id),
            "--data-dir", str(args.data_dir), "--public-head", str(args.public_head),
            "--partition-audit", str(args.partition_audit), "--split", "validation", "--public-example",
        ]
        with (root / "replay.log").open("x", encoding="utf-8") as errors:
            replay = json.loads(subprocess.check_output(
                replay_command, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[0][1]},
                stderr=errors, text=True,
            ))
        journals = [reconcile(path) for path in journal_paths]
        expected_count = RECIPE["rounds"] if args.mode == "ring" else 1
        for old, new in zip(previous, journals, strict=True):
            if (new["charged_steps"] - (old or {}).get("charged_steps", 0) != steps
                    or new["reservations"] - (old or {}).get("reservations", 0) != expected_count
                    or new["epsilon"] > args.cumulative_cap):
                raise ValueError("The release journals do not reconcile to the completed demo")
        checkpoint = root / args.run_id / "node-0/adapter/adapter_model.safetensors"
        with checkpoint.open("rb") as file:
            checkpoint_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        write_report(root / "verified.json", {
            "status": "verified", "revision": revision, "run_id": args.run_id,
            "model": args.model, "model_revision": MODEL_REVISIONS[args.model],
            "checkpoint": str(checkpoint.relative_to(root)),
            "checkpoint_sha256": checkpoint_sha256,
            "physical_gpu_uuids": [uuid for _, uuid in devices],
            "trial": trial, "checkpoint_replay": replay, "journals": journals,
            "elapsed_seconds": perf_counter() - started,
        })
    except Exception as error:
        write_report(root / "failure.json", {"status": "failed", "run_id": args.run_id, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--partition-audit", required=True, type=Path)
    parser.add_argument("--public-head", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("ring", "one-time"), default="ring")
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--journal-dir", type=Path)
    parser.add_argument("--cumulative-cap", type=float, default=2)
    args = parser.parse_args()
    if not args.run_id.strip() or Path(args.run_id).name != args.run_id or args.run_id in {".", "..", "journals"}:
        parser.error("Run ID must be a nonempty name for one experiment directory")
    if not math.isfinite(args.cumulative_cap) or args.cumulative_cap <= 0:
        parser.error("The cumulative cap must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()

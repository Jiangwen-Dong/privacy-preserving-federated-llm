"""Run one federated client per torchrun rank."""

import argparse
import hashlib
import json
import math
import os
import random
import sqlite3
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector
from safetensors.torch import load_file

from .aggregation import aggregate_update, require_same_fingerprint
from .data import (
    BENCHMARKS,
    MODEL_ID,
    MODEL_REVISIONS,
    load_client_data,
    manifest_digest,
    synthetic_data,
)
from .metrics import classification_scores
from .model import DEFAULT_LORA_RANK, build_model, confusion_matrix, evaluate, train_round
from .one_time import adapter_digest, release_once
from .privacy import PrivacyLedger
from .public_head import initialize_public_head
from .release_journal import ACCOUNTANT_VERSION, ReleaseJournal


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
    parser.add_argument("--mode", choices=["local", "central", "ring", "chunked-ring", "one-time"], default="ring")
    parser.add_argument("--task", choices=[*BENCHMARKS, "synthetic"], default="banking77")
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL_ID)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--rounds", type=positive_int, default=10)
    parser.add_argument("--local-steps", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--eval-batch-size", type=positive_int, default=64)
    parser.add_argument("--eval-limit", type=positive_int)
    parser.add_argument("--eval-split", choices=["validation", "test"])
    parser.add_argument("--max-length", type=positive_int, default=64)
    parser.add_argument("--lora-rank", type=positive_int, default=DEFAULT_LORA_RANK,
                        help="Trainable adapter rank. LoRA alpha is twice the rank.")
    parser.add_argument("--lr", type=positive_float, default=5e-4)
    parser.add_argument("--clip", type=positive_float, default=1.0)
    parser.add_argument(
        "--noise-multiplier",
        type=positive_float,
        default=1.0,
        help="Gaussian standard deviation as a multiple of 2 × clip",
    )
    parser.add_argument("--delta", type=positive_float, default=1e-5)
    parser.add_argument("--max-epsilon", type=positive_float, help="Abort before training if any rank exceeds this budget.")
    parser.add_argument("--release-journal", help="Site-local root for persistent DP update reservations.")
    parser.add_argument("--release-run-id", help="Fresh run ID shared by the participating sites.")
    parser.add_argument("--release-max-epsilon", type=positive_float, help="Cumulative site cap for the journal.")
    parser.add_argument("--init-release-journal", action="store_true", help="Enroll a new site journal once.")
    privacy_mode = parser.add_mutually_exclusive_group()
    privacy_mode.add_argument("--no-dp", action="store_true")
    privacy_mode.add_argument("--clip-only", action="store_true",
                              help="Public-data diagnostic with clipping and zero noise.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir")
    parser.add_argument("--local-timing", action="store_true",
                        help="Keep timing in per-rank logs instead of reducing it across peers.")
    parser.add_argument("--compare-local", action="store_true",
                        help="Compare pre-release local models on published CFPB validation holdouts.")
    parser.add_argument("--data-dir", help="Prepared client shards and public holdout.")
    parser.add_argument("--partition-audit", help="Checksum manifest for a prepared public benchmark.")
    parser.add_argument("--client-id", type=int,
                        help="Select a prepared shard for single-process local training.")
    parser.add_argument("--public-head", help="Directory containing a calibrated public intent head.")
    parser.add_argument("--public-head-max-length", type=positive_int,
                        help="Input length used to calibrate the public head. Defaults to --max-length.")
    trainable = parser.add_mutually_exclusive_group()
    trainable.add_argument("--freeze-lora-a", action="store_true",
                           help="Keep common LoRA A fixed while adapting B and the classifier.")
    trainable.add_argument("--freeze-intent-head", action="store_true",
                           help="Keep the calibrated intent head fixed during adaptation.")
    trainable.add_argument("--head-only", action="store_true",
                           help="Train only the calibrated intent head and freeze the LoRA adapter.")
    args = parser.parse_args()
    args.eval_split = args.eval_split or ("validation" if args.task == "cfpb" else "test")
    if args.compare_local and (args.task != "cfpb" or args.mode != "one-time" or args.eval_split != "validation"):
        parser.error("--compare-local requires a one-time CFPB public validation run")
    if args.delta >= 1:
        parser.error("--delta must be less than one")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2³² − 1")
    if args.task in BENCHMARKS and not args.data_dir:
        parser.error("The benchmark requires --data-dir from python -m fedllm.prepare")
    if args.task == "synthetic" and (args.client_id is not None or args.eval_split != "test"):
        parser.error("--client-id and --eval-split validation require a prepared benchmark")
    if args.task == "synthetic" and args.partition_audit is not None:
        parser.error("--partition-audit requires a prepared benchmark")
    if args.task == "synthetic" and args.model != MODEL_ID:
        parser.error("The synthetic task uses its built-in tiny model")
    if args.client_id is not None and args.client_id < 0:
        parser.error("--client-id must be nonnegative")
    if args.public_head is not None and args.task == "synthetic":
        parser.error("--public-head requires a prepared benchmark")
    if args.public_head_max_length is not None and args.public_head is None:
        parser.error("--public-head-max-length requires --public-head")
    if args.public_head is not None and args.public_head_max_length is None:
        args.public_head_max_length = args.max_length
    if args.freeze_intent_head and args.public_head is None:
        parser.error("--freeze-intent-head requires --public-head")
    if args.head_only and args.public_head is None:
        parser.error("--head-only requires --public-head")
    args.no_dp = args.no_dp or args.clip_only
    if args.no_dp and args.max_epsilon is not None:
        parser.error("--max-epsilon requires DP")
    release_settings = (args.release_journal, args.release_run_id, args.release_max_epsilon)
    if args.mode == "chunked-ring" and not all(release_settings):
        parser.error("Chunked ring requires the journal settings")
    if args.mode == "one-time" and (not all(release_settings) or not args.run_dir or args.freeze_intent_head):
        parser.error("One-time release requires the journal settings, --run-dir and a trainable classifier")
    if any(release_settings) or args.init_release_journal:
        if not all(release_settings) or not args.release_run_id.strip():
            parser.error("Release accounting requires a journal, run ID and cumulative epsilon cap")
        if args.no_dp or args.mode == "local":
            parser.error("Release accounting requires DP federation")
        if args.task in BENCHMARKS and args.partition_audit is None:
            parser.error("Release accounting for a benchmark requires a pinned partition audit")
    return args


@torch.no_grad()
def load_parameters(parameters, vector):
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.copy_(vector[offset:end].view_as(parameter))
        offset = end


@torch.no_grad()
def check_federation(args, data, model, public_head_sha256, partition_audit):
    paths = {"data_dir", "run_dir", "public_head", "partition_audit", "release_journal", "init_release_journal"}
    shared_args = {key: value for key, value in vars(args).items() if key not in paths}
    payload = {
        "args": shared_args, "benchmark": data.benchmark, "model_revision": MODEL_REVISIONS[args.model],
        "public_head_sha256": public_head_sha256,
        "partition_audit": partition_audit,
    }
    if getattr(args, "release_journal", None) is not None:
        payload["release_accountant_version"] = ACCOUNTANT_VERSION
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad or ".lora_" in name:
            digest.update(f"{name}:{tuple(parameter.shape)}".encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    require_same_fingerprint(digest.digest())


def reserve_round_update(journal, run_id, round_no, steps, update):
    error = None
    try:
        if not journal.reserve(run_id, round_no, steps, memoryview(update.numpy())):
            raise ValueError("Release already reserved. Automatic resend is disabled")
    except (ValueError, OSError, sqlite3.Error) as exc:
        error = exc
    ready = torch.tensor(int(error is None))
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if not ready.item():
        if error is not None:
            raise error
        raise ValueError("A peer could not reserve its privacy budget")


def run(args, rank, nodes, device):
    torch.manual_seed(args.seed)
    shard = rank if args.client_id is None else args.client_id
    partition_audit = None
    if args.partition_audit is not None:
        partition_audit = json.loads(Path(args.partition_audit).read_text(encoding="utf-8"))
        if not isinstance(partition_audit, dict):
            raise ValueError("Partition audit must be a JSON object")
    if args.task in BENCHMARKS:
        expected_nodes = nodes if args.client_id is None else None
        data = load_client_data(args.data_dir, shard, expected_nodes, args.max_length,
                                args.eval_split, task=args.task, partition_audit=partition_audit, model_id=args.model)
    else:
        data = synthetic_data(rank, args.seed, args.max_length)
    if args.batch_size > len(data.train):
        raise ValueError("--batch-size exceeds the size of this client's training partition")

    privacy = None
    if args.no_dp:
        sampler = random.Random(args.seed + rank)
        noise_rng = None
    else:
        privacy = PrivacyLedger(
            len(data.train), args.batch_size, args.clip, args.noise_multiplier, args.delta
        )
        if args.max_epsilon is not None:
            planned = privacy.epsilon_after(args.rounds * args.local_steps)
            if planned > args.max_epsilon:
                raise ValueError(f"Node {rank} planned ε={planned:.6g} exceeds --max-epsilon")
        sampler = random.SystemRandom()
        noise_rng = torch.Generator(device=device)
        noise_rng.seed()

    model = build_model(args.task, data, device, lora_rank=args.lora_rank, freeze_lora_a=args.freeze_lora_a,
                        model_id=args.model)
    public_head_sha256 = None
    if args.public_head is not None:
        public_head_sha256 = initialize_public_head(
            model, data, args.public_head, args.public_head_max_length,
            freeze=args.freeze_intent_head, head_only=args.head_only, model_id=args.model,
        )
    parameters = [param for param in model.parameters() if param.requires_grad]
    if nodes > 1:
        check_federation(args, data, model, public_head_sha256, partition_audit)
    journal = None
    if args.release_journal is not None:
        data_identity = (partition_audit["shard_sha256"][shard] if partition_audit is not None
                         else {"seed": args.seed, "max_length": args.max_length})
        journal = ReleaseJournal(Path(args.release_journal) / f"node-{rank}.sqlite3",
                                 {"task": args.task, "site_rank": rank, "world_size": nodes, "data": data_identity},
                                 privacy, args.release_max_epsilon, initialize=args.init_release_journal)
        journal.begin_run(args.release_run_id)
    output = None
    if args.run_dir:
        output = Path(args.run_dir) / f"node-{rank}"
        output.mkdir(parents=True, exist_ok=False)

    config = {
        **vars(args),
        "world_size": nodes,
        "node": rank,
        "shard_id": shard,
        "public_head_sha256": public_head_sha256,
        "train_examples": len(data.train),
        "trainable_parameters": sum(param.numel() for param in parameters),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
    }
    if args.task in BENCHMARKS:
        dataset, revision = BENCHMARKS[args.task]
        config.update(
            model=args.model,
            model_revision=MODEL_REVISIONS[args.model],
            dataset=dataset,
            dataset_revision=revision,
        )
        config["partition_seed"] = data.benchmark.get("partition_seed", data.benchmark["seed"])
        config["partition_alpha"] = data.benchmark.get("alpha")
        config["benchmark_sha256"] = manifest_digest(data.benchmark)
        if partition_audit is not None:
            config["partition_audit_sha256"] = manifest_digest(partition_audit)
    print(json.dumps({"event": "config", **config}), flush=True)
    if nodes > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rounds = []
    receipt = None
    pre_release_confusion = None
    repeated = args.mode in ("ring", "chunked-ring", "central")
    run_start = perf_counter()

    for round_no in range(1, args.rounds + 1):
        step_start = perf_counter()
        if repeated:
            start_vector = parameters_to_vector(parameters).detach()
        clipping = train_round(
            model, parameters, data.train, args, device, sampler, noise_rng, privacy,
            clip_only=args.clip_only,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        trained = perf_counter()

        payload_bytes = 0
        if repeated:
            update = (parameters_to_vector(parameters).detach() - start_vector).cpu()
            if journal is not None:
                reserve_round_update(journal, args.release_run_id, round_no, privacy.steps, update)
            average, payload_bytes = aggregate_update(update, args.mode, rank, nodes, round_no)
            load_parameters(parameters, start_vector + average.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        elif args.mode == "one-time" and round_no == args.rounds:
            if args.compare_local:
                pre_release_confusion = confusion_matrix(
                    model, data.test, len(data.label_names), device, args.eval_batch_size, args.eval_limit, args.seed
                )
            fingerprint, payload_bytes = release_once(
                model, head_only=args.head_only, freeze_lora_a=args.freeze_lora_a, rank=rank, nodes=nodes,
                reserve=lambda vector: reserve_round_update(journal, args.release_run_id, 1, privacy.steps, vector),
            )
            receipt = {"run_id": args.release_run_id, "sites": nodes, "through_step": privacy.steps,
                       "adapter_sha256": fingerprint}
        finished = perf_counter()
        metrics = {
            "round": round_no,
            "train_s": trained - step_start,
            "aggregation_s": finished - trained,
            "round_s": finished - step_start,
            "sent_payload_bytes": payload_bytes,
            "received_payload_bytes": payload_bytes,
            "completed_private_steps": privacy.steps if privacy is not None else 0,
        }
        if clipping is not None:
            metrics.update(clipping)
        rounds.append(metrics)
        print(json.dumps({"event": "round", "node": rank, **metrics}), flush=True)

    total_train_s = perf_counter() - run_start
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    heldout = evaluate(
        model, data.test, len(data.label_names), device,
        args.eval_batch_size, args.eval_limit, args.seed,
    )
    epsilon = None if privacy is None else privacy.epsilon_after(privacy.steps)
    summary = {
        **heldout,
        "total_train_s": total_train_s,
        "peak_train_vram_bytes": peak_vram_bytes,
        "epsilon": epsilon,
        "delta": None if args.no_dp else args.delta,
        "privacy": None if privacy is None else privacy.evidence(),
    }
    if pre_release_confusion is not None:
        # Only publish after the same local parameters have cleared the one-time release gate.
        summary["local_before_release"] = classification_scores(pre_release_confusion)
        dist.all_reduce(pre_release_confusion)
        summary["pooled_local_before_release"] = classification_scores(pre_release_confusion)
    means = torch.tensor([heldout["accuracy"], heldout["macro_f1"]], dtype=torch.float64)
    maximums = torch.tensor(
        [epsilon or 0] if args.local_timing else [epsilon or 0, total_train_s],
        dtype=torch.float64,
    )
    if nodes > 1:
        dist.all_reduce(means, op=dist.ReduceOp.SUM)
        dist.all_reduce(maximums, op=dist.ReduceOp.MAX)
    summary.update(
        mean_accuracy=means[0].item() / nodes,
        mean_macro_f1=means[1].item() / nodes,
        max_train_s=None if args.local_timing else maximums[1].item(),
        max_epsilon=None if args.no_dp else maximums[0].item(),
    )
    if output is not None:
        model.save_pretrained(output / "adapter", save_embedding_layers=False)
        if receipt is not None:
            saved = load_file(output / "adapter/adapter_model.safetensors")
            if adapter_digest(saved) != receipt["adapter_sha256"]:
                raise ValueError("Saved adapter differs from the exchanged model")
            require_same_fingerprint(bytes.fromhex(receipt["adapter_sha256"]))
            summary["release_receipt"] = receipt
            summary["seconds_to_verified_checkpoint"] = perf_counter() - run_start
        (output / "metrics.json").write_text(
            json.dumps({"config": config, "rounds": rounds, "summary": summary}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"event": "summary", "node": rank, **summary}), flush=True)


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    nodes = int(os.environ.get("WORLD_SIZE", "1"))
    if args.client_id is not None and (nodes != 1 or args.mode != "local"):
        raise SystemExit("--client-id requires single-process local training.")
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

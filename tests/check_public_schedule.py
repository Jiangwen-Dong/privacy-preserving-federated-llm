"""Public-only, paired training controls with the same update schedule as the 0.5B ring.

No private data or release. Seeds are deliberately public. Keep this diagnostic
outside the campaign and never reuse its sampling or random streams for DP.
"""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from fedllm.aggregation import aggregate_update, require_same_fingerprint
from fedllm.causal import predict
from fedllm.data import MODEL_ID, manifest_digest, read_records
from fedllm.idle_run import check_devices
from fedllm.one_time import adapter_digest
from fedllm.privacy import PrivacyLedger
from fedllm.prompt_dp import AdapterSpace, private_step, trainable_linears
from fedllm.routing_beam import infer
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_eval import Evaluation, score_predictions
from fedllm.routing_plan import REFERENCE_AUDITS, find_trial, open_plan, settings
from fedllm.routing_train import snapshot

REPEATS = (42, 43, 44)
OBJECTIVES = ("sft", "rloo")
CONDITIONS = ("clip", "noise")


def allowed_files():
    names = ["campaign/plan.json", "campaign/plan.sha256"]
    for task in TASKS:
        names.extend(f"data/{task}/reference/{p}" for p in (
            "audit.json", "public/benchmark.json", "public/calibration.jsonl", "public/validation.jsonl"))
        names.extend(f"warm/{task}-0.5B/{p}" for p in ("adapter.safetensors", "calibration.json"))
    return names


def stage(source, root):
    """Copy the public artifacts and plan only into a new, separate directory."""
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {}
    for name in allowed_files():
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected regular public files")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        value = path.read_bytes()
        target.write_bytes(value)
        files[name] = sha256(value).hexdigest()
    validate_files(root)
    for task in TASKS:
        public_rows(root, task)
    plan = open_plan(root / "campaign")
    print(json.dumps({"public_inputs": files, "campaign_sha256": manifest_digest(plan)}))


def validate_files(root):
    paths = list(root.rglob("*"))
    actual = {str(p.relative_to(root)) for p in paths if p.is_file()}
    if (root.is_symlink() or any(p.is_symlink() for p in paths) or actual != set(allowed_files())):
        raise ValueError("Expected isolated public inputs only")


def public_rows(root, task):
    reference = root / "data" / task / "reference"
    audit = json.loads((reference / "audit.json").read_text())
    if manifest_digest(audit) != REFERENCE_AUDITS[task]:
        raise ValueError("Unrecognized calibration provenance")
    return read_records(reference / "public/calibration.jsonl", audit["public_sha256"]["calibration"])


def streams(task, repeat, rank, count):
    """Identical public draws across objectives and treatment levels, independent by site and repeat."""
    if task not in TASKS or repeat not in REPEATS or rank not in range(3) or count < 128:
        raise ValueError("Unexpected public draw dimensions")
    base = 490000 + 1000 * TASKS.index(task) + 100 * (repeat - 42) + 10 * rank
    sampler = random.Random(base)
    batches = [sampler.sample(range(count), 128) for _ in range(12)]
    return batches, base + 1, base + 2


def verified_recipe(trial, task, repeat, objective, condition):
    if (task not in TASKS or repeat not in REPEATS or condition not in CONDITIONS or objective not in OBJECTIVES
            or trial["run_id"] != f"{task}-{objective}-{repeat}" or trial["arm"] != objective
            or trial["task"] != task or trial["seed"] != repeat or trial["warm"] != f"{task}-0.5B"
            or trial.get("rollout_prompts", 0) or len(trial["sizes"]) != 3
            or trial["partition_audit_sha256"] != REFERENCE_AUDITS[task]
            or any(trial[k] != v for k, v in settings(objective).items())
            or not 0 < trial["noise_multiplier"] < math.inf):
        raise ValueError("Expected the unmodified reference schedule")
    return trial["noise_multiplier"] if condition == "noise" else 0.


def train(args, visible, rank):
    root, task, repeat = args.root, args.task, args.repeat
    identifier = f"{task}-{args.objective}-{repeat}"
    name = f"{identifier}-{args.condition}"
    out = args.output / name
    if root.resolve() == out.resolve() or root.resolve() in out.resolve().parents:
        raise ValueError("Keep results outside the public input copy")
    validate_files(root)
    rows = public_rows(root, task)
    trial, digest = find_trial(root / "campaign", identifier)
    sigma = verified_recipe(trial, task, repeat, args.objective, args.condition)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("Expected BF16 support")
    torch.manual_seed(repeat)
    evaluator = Evaluation(root / "data" / task / "reference", task, MODEL_ID, root / "warm" / trial["warm"], device)
    if (manifest_digest(evaluator.benchmark) != trial["benchmark_sha256"]
            or evaluator.public["adapter_sha256"] != trial["public_adapter_sha256"]):
        raise ValueError("Mismatched public adapter or benchmark")
    public = evaluator.codec.encode(rows)
    classes = len(evaluator.codec.answers)
    if torch.bincount(public.tensors[-1], minlength=classes).tolist() != [10] * classes:
        raise ValueError("Use the audited ten-shot calibration records only")
    batches, noise_seed, policy_seed = streams(task, repeat, rank, len(public))
    noise = torch.Generator(device=device).manual_seed(noise_seed)
    policy = torch.Generator(device=device).manual_seed(policy_seed)
    model = evaluator.model
    space = AdapterSpace(trainable_linears(model))
    if space.vector().numel() != 196608:
        raise ValueError("Expected the 0.5B full B update")
    revision = os.environ["FEDLLM_REVISION"]
    fingerprint = manifest_digest([name, digest, trial, sigma, revision, adapter_digest(snapshot(model))])
    require_same_fingerprint(bytes.fromhex(fingerprint))
    if rank == 0:
        out.mkdir(exist_ok=False, parents=True)
    dist.barrier()
    # The ledger supplies the batch divisor, clipping radius, scale and step counter.
    # There is no epsilon claim for deterministic training on known public rows.
    scale = PrivacyLedger(len(public), 128, 1., sigma, trial["delta"])
    # Substitute ordered draws only in the prompt gradient module in this isolated public worker.
    sampled = []

    def next_batch(population, k):
        if population != range(len(public)) or k != 128:
            raise ValueError("Unexpected public sampling request")
        sample = batches[len(sampled)]
        sampled.append(sample)
        return sample

    public_random = SimpleNamespace(SystemRandom=lambda: SimpleNamespace(sample=next_batch))
    measured = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    for number in range(1, 5):
        initial = space.vector()
        opt = torch.optim.AdamW(space.parameters, lr=trial["lr"], weight_decay=0.)
        start = perf_counter()
        with patch("fedllm.prompt_dp.random", public_random):
            for _ in range(3):
                private_step(model, space, public, opt, scale, evaluator.codec, args.objective, noise, policy,
                             samples=4)
        torch.cuda.synchronize()
        trained = perf_counter()
        averaged, sent = aggregate_update((space.vector() - initial).cpu(), "chunked-ring", rank, 3, number)
        space.load(initial + averaged.to(device))
        torch.cuda.synchronize()
        measured.append(dict(round=number, train_s=trained - start, seconds=perf_counter() - start, sent=sent))
    elapsed = perf_counter() - begin
    peak = torch.cuda.max_memory_allocated(device)
    state = snapshot(model)
    state_hash = adapter_digest(state)
    require_same_fingerprint(bytes.fromhex(state_hash))
    if (scale.steps != 12 or sampled != batches or sum(r["sent"] for r in measured) != 4194304
            or state_hash == trial["public_adapter_sha256"] or not all(v.isfinite().all() for v in state.values())):
        raise ValueError("Unexpected public simulation")
    worker = dict(rank=rank, steps=scale.steps, rounds=measured, seconds=elapsed, peak_bytes=peak,
                  ordered_draws=manifest_digest(sampled), distinct=len({i for batch in sampled for i in batch}),
                  adapter_sha256=state_hash, gpu_uuid=visible[rank])
    write_json(out / f"worker-{rank}.json", worker)
    dist.barrier()
    if rank == 0:
        live = predict(model, evaluator.codec, evaluator.validation, device)
        save_file(state, out / "adapter.safetensors")
        restored = load_file(out / "adapter.safetensors")
        if adapter_digest(restored) != state_hash:
            raise ValueError("Checkpoint changed")
        evaluator.install(restored)
        raw = predict(model, evaluator.codec, evaluator.validation, device)
        if not torch.equal(live, raw):
            raise ValueError("Prediction changed after reloading")
        beam = infer(evaluator, evaluator.validation, 4)
        scores = {}
        for mode, predictions in (("raw", raw), ("beam4", beam)):
            scores[mode] = score_predictions(evaluator.validation.tensors[-1], predictions,
                                             evaluator.audit, evaluator.audit)
            write_json(out / f"{mode}.json", predictions.tolist())
        workers = [json.loads((out / f"worker-{i}.json").read_text()) for i in range(3)]
        result = dict(case=name, revision=revision, campaign_sha256=digest, task=task, objective=args.objective,
                      condition=args.condition, repeat=repeat, shared_public_pool=len(public), private_records=0,
                      deterministic_public_only=True, stddev_on_sum=scale.noise_stddev, scores=scores,
                      start=trial["public_adapter_sha256"], adapter_sha256=state_hash, workers=workers)
        write_json(out / "complete.json", result)
        print(name, scores["raw"]["macro_f1"], scores["beam4"]["macro_f1"], flush=True)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Dedicated folder for public inputs only")
    parser.add_argument("--stage-from", type=Path, help="Copy only the plan, public warm starts and public inputs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--repeat", type=int, choices=REPEATS)
    args = parser.parse_args()
    if args.stage_from is not None:
        if any((args.output, args.task, args.objective, args.condition, args.repeat)):
            parser.error("Stage and run separately")
        stage(args.stage_from, args.root)
        return
    if not all((args.output, args.task, args.objective, args.condition, args.repeat)):
        parser.error("Supply --output, --task, --objective, --condition and --repeat")
    if int(os.environ["WORLD_SIZE"]) != 3:
        raise ValueError("Three logical workers required")
    visible = check_devices(3)
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    try:
        train(args, visible, int(os.environ["RANK"]))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

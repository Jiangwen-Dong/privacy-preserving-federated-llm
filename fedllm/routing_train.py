"""One journaled federated run of the public generative-routing campaign."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict
from safetensors.torch import save_file

from .__main__ import reserve_round_update
from .aggregation import aggregate_update, require_same_fingerprint
from .causal import RoutingCodec, build_generator, predict, routing_scores
from .data import MODEL_REVISIONS, manifest_digest, read_client_records
from .idle_run import check_devices
from .one_time import adapter_digest, release_once
from .privacy import PrivacyLedger
from .prompt_dp import AdapterSpace, private_step, trainable_linears
from .public_sft import load_start
from .release_journal import ReleaseJournal
from .routing_data import write_json
from .routing_plan import find_trial, settings


def objective_at(trial, round_no):
    policy = trial["objective"]
    if policy == "hybrid":
        return "sft" if round_no <= trial["rounds"] // 2 else "rloo"
    return policy


def snapshot(model):
    return {name: value.detach().cpu().contiguous().clone()
            for name, value in get_peft_model_state_dict(model, save_embedding_layers=False).items()}


def train(args, trial, plan_digest, rank, nodes, visible):
    if (nodes != len(trial["sizes"]) or trial["model_revision"] != MODEL_REVISIONS[trial["model"]]
            or any(trial[k] != v for k, v in settings(trial["arm"]).items())):
        raise ValueError("Unexpected federation, revision or training configuration")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("Expected BF16 support")
    torch.manual_seed(trial["seed"])
    data = args.data / trial["task"] / trial["kind"]
    audit = json.loads((data / "audit.json").read_text())
    if manifest_digest(audit) != trial["partition_audit_sha256"] or audit["shard_sizes"] != trial["sizes"]:
        raise ValueError("The enrolled shard audit changed")
    rows, validation, benchmark = read_client_records(data, rank, nodes, "validation",
                                                      task=trial["task"], partition_audit=audit)
    if (manifest_digest(benchmark) != trial["benchmark_sha256"] or len(rows) != trial["sizes"][rank]
            or len(validation) != benchmark["validation_records"]):
        raise ValueError("Unexpected local or evaluation records")
    ledger = PrivacyLedger(len(rows), trial["batch_size"], trial["clip"], trial["noise_multiplier"], trial["delta"])
    planned_steps = trial["rounds"] * trial["local_steps"]
    if ledger.batch_size > len(rows) or not 0 < ledger.epsilon_after(planned_steps) <= trial["max_epsilon"]:
        raise ValueError("Infeasible privacy schedule")
    codec = RoutingCodec(trial["model"], trial["task"], benchmark["label_names"])
    training = codec.encode(rows)
    holdout = codec.encode(validation)
    model = build_generator(trial["model"], device)
    public = load_start(model, args.warm / trial["warm"], codec, benchmark, audit)
    if public["adapter_sha256"] != trial["public_adapter_sha256"]:
        raise ValueError("Warm start is outside the plan")
    layers = trainable_linears(model)
    space = AdapterSpace(layers, trial["space"])
    coordinates = space.vector().numel()
    layout = [(name, list(p.shape)) for name, p in model.named_parameters() if p.requires_grad]
    revision = os.environ["FEDLLM_REVISION"]
    fingerprint = manifest_digest({"plan": plan_digest, "trial": trial, "layout": layout, "revision": revision,
                                   "adapter": adapter_digest(snapshot(model)), "coordinates": coordinates})
    require_same_fingerprint(bytes.fromhex(fingerprint))
    run_id = trial["run_id"]
    root = args.campaign / run_id
    site = root / f"node-{rank}"
    # A second launch of any slot fails before training. Never reopen an interrupted run for reuse.
    site.mkdir(parents=True, exist_ok=False)
    journal = ReleaseJournal(site / "release.sqlite3",
                             {"campaign": plan_digest, "run_id": run_id, "rank": rank,
                              "shard": audit["shard_sha256"][rank]},
                             ledger, trial["max_epsilon"], initialize=True)
    journal.begin_run(run_id)
    noise_rng = torch.Generator(device=device)
    rollout_rng = torch.Generator(device=device)
    noise_rng.seed()
    rollout_rng.seed()
    config = {**trial, "world_size": nodes, "node": rank, "shard_id": rank, "train_examples": len(training),
              "trainable_parameters": coordinates, "no_dp": False, "freeze_lora_a": True, "lora_rank": 8,
              "release_run_id": run_id, "release_max_epsilon": trial["max_epsilon"],
              "campaign_sha256": plan_digest, "training_fingerprint": fingerprint, "revision": revision,
              "gpu_uuid": visible[rank], "torch_version": torch.__version__, "eval_split": "validation"}
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(device)
    rounds = []
    receipt = None
    begin = perf_counter()
    for number in range(1, trial["rounds"] + 1):
        objective = objective_at(trial, number)
        started = perf_counter()
        initial = space.vector()
        optimizer = torch.optim.AdamW(space.parameters, lr=trial["lr"], weight_decay=0.)
        for _ in range(trial["local_steps"]):
            private_step(model, space, training, optimizer, ledger, codec, objective, noise_rng, rollout_rng,
                         samples=trial["rollouts"],
                         rollout_prompts=trial.get("rollout_prompts", 0) if objective == "rloo" else 0)
        torch.cuda.synchronize()
        trained = perf_counter()
        sent = 0
        if trial["mode"] == "chunked-ring":
            update = (space.vector() - initial).cpu()
            reserve_round_update(journal, run_id, number, ledger.steps, update)
            averaged, sent = aggregate_update(update, "chunked-ring", rank, nodes, number)
            space.load(initial + averaged.to(device))
        elif number == trial["rounds"]:
            if trial["mode"] != "one-time" or trial["space"] != "full":
                raise ValueError("Unsupported one-time release")
            local = snapshot(model)
            fingerprint, sent = release_once(
                model, head_only=False, freeze_lora_a=True, rank=rank, nodes=nodes,
                reserve=lambda vector: reserve_round_update(journal, run_id, 1, ledger.steps, vector))
            # Store only the same DP parameters whose transmission the journal already charged.
            save_file(local, site / "local.safetensors")
            receipt = {"run_id": run_id, "sites": nodes, "through_step": ledger.steps,
                       "adapter_sha256": fingerprint}
        torch.cuda.synchronize()
        finished = perf_counter()
        rounds.append({"round": number, "objective": objective, "completed_private_steps": ledger.steps,
                       "sent_payload_bytes": sent, "received_payload_bytes": sent, "train_s": trained - started,
                       "aggregation_s": finished - trained, "round_s": finished - started})
        if rank == 0:
            print(json.dumps({"run_id": run_id, **rounds[-1]}), flush=True)
    elapsed = perf_counter() - begin
    peak = torch.cuda.max_memory_allocated(device)
    state = snapshot(model)
    digest = adapter_digest(state)
    require_same_fingerprint(bytes.fromhex(digest))
    if not all(weight.isfinite().all() for weight in state.values()):
        raise ValueError("Non-finite model state")
    model.save_pretrained(site / "adapter", save_embedding_layers=False)
    bound = ledger.epsilon_after(ledger.steps)
    maximum = torch.tensor(bound, dtype=torch.float64)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    summary = {"privacy": ledger.evidence(), "delta": ledger.delta, "epsilon": bound,
               "max_epsilon": maximum.item(), "peak_train_vram_bytes": peak, "total_train_s": elapsed,
               "adapter_sha256": digest}
    if receipt is not None:
        summary["release_receipt"] = receipt
    # Every peer has the identical tensor digest. Check fresh replay against one live prediction vector.
    if rank == 0:
        prediction = predict(model, codec, holdout, device)
        summary["prediction_sha256"] = manifest_digest(prediction.tolist())
        summary["validation"] = routing_scores(holdout.tensors[-1], prediction, len(codec.answers))
        print(json.dumps(summary))
    write_json(site / "metrics.json", {"config": config, "rounds": rounds, "summary": summary})
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    trial, plan_digest = find_trial(args.campaign, args.run_id)
    nodes, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    visible = check_devices(nodes)
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    try:
        train(args, trial, plan_digest, rank, nodes, visible)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

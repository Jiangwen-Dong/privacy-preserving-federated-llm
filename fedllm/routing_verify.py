"""Reconcile each planned routing release and replay every distinct federated model."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from safetensors.torch import load_file

from .data import manifest_digest
from .idle_run import check_devices
from .one_time import adapter_digest
from .prompt_dp import trainable_linears
from .release_journal import read_settings, reconcile
from .routing_data import write_json
from .routing_eval import Evaluation
from .routing_plan import find_trial
from .routing_train import objective_at
from .verify import verify_run


def journal_check(site, trial, plan_digest, rank, shard, epsilon):
    path = site / "release.sqlite3"
    proof = reconcile(path)
    expected = {"campaign": plan_digest, "run_id": trial["run_id"], "rank": rank, "shard": shard}
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        settings = read_settings(connection)
        releases = connection.execute(
            "SELECT run_id, round_no, through_step, digest FROM releases ORDER BY round_no").fetchall()
        runs = connection.execute("SELECT id FROM runs").fetchall()
    steps = trial["rounds"] * trial["local_steps"]
    count = trial["rounds"] if trial["mode"] == "chunked-ring" else 1
    schedule = [(trial["run_id"], n, n * (steps // count)) for n in range(1, count + 1)]
    mechanism = {k: trial[k] for k in ("delta", "noise_multiplier", "batch_size", "clip")}
    mechanism["dataset_size"] = trial["sizes"][rank]
    if (proof["binding"] != expected or proof["max_epsilon"] != trial["max_epsilon"]
            or settings["mechanism"] != mechanism or proof["charged_steps"] != steps
            or proof["reservations"] != count or not math.isclose(proof["epsilon"], epsilon, rel_tol=1e-10)
            or proof["epsilon"] > trial["max_epsilon"] or runs != [(trial["run_id"],)]
            or [release[:3] for release in releases] != schedule
            or any(len(bytes.fromhex(row[3])) != 32 for row in releases)):
        raise ValueError("Privacy journal does not reconcile to its campaign slot")
    if trial["mode"] == "one-time":
        state = load_file(site / "local.safetensors")
        sent = torch.cat([v.flatten() for k, v in sorted(state.items()) if ".lora_A." not in k])
        if hashlib.sha256(memoryview(sent.numpy())).hexdigest() != releases[0][-1]:
            raise ValueError("Local DP state differs from the reserved one-time message")
    return proof


def verify_evidence(root, trial, plan_digest, audit):
    privacy = verify_run(root)
    reports, journals, checksums = [], [], []
    first_digest = None
    for rank, size in enumerate(trial["sizes"]):
        site = root / f"node-{rank}"
        report = json.loads((site / "metrics.json").read_text())
        config, summary = report["config"], report["summary"]
        if (any(config[k] != v for k, v in trial.items()) or config["campaign_sha256"] != plan_digest
                or config.get("rollout_prompts", 0) != trial.get("rollout_prompts", 0)
                or config["world_size"] != len(trial["sizes"]) or config["train_examples"] != size
                or config["shard_id"] != rank or config["node"] != rank or config["eval_split"] != "validation"
                or config["release_run_id"] != trial["run_id"] or config["release_max_epsilon"] != trial["max_epsilon"]
                or not config["freeze_lora_a"] or config["lora_rank"] != 8
                or any(row["objective"] != objective_at(trial, row["round"]) for row in report["rounds"])):
            raise ValueError("Worker configuration differs from the committed experimental design")
        journals.append(journal_check(site, trial, plan_digest, rank, audit["shard_sha256"][rank],
                                      privacy["per_node_epsilon"][rank]))
        path = site / "adapter/adapter_model.safetensors"
        with path.open("rb") as file:
            checksums.append(hashlib.file_digest(file, "sha256").hexdigest())
        digest = adapter_digest(load_file(path))
        if (digest != summary["adapter_sha256"] or (first_digest is not None and digest != first_digest)
                or (trial["mode"] == "one-time" and digest != summary["release_receipt"]["adapter_sha256"])):
            raise ValueError("Model differs from its handoff or a peer")
        first_digest = digest
        reports.append(report)
    devices = [r["config"]["gpu_uuid"] for r in reports]
    if len(set(devices)) != len(devices):
        raise ValueError("GPU assignments overlap")
    totals = [sum(row["sent_payload_bytes"] for row in report["rounds"]) for report in reports]
    return {"privacy": privacy, "journals": journals, "adapter_sha256": first_digest,
            "checkpoint_sha256": checksums, "gpu_uuids": devices, "sent_payload_bytes": sum(totals),
            "busiest_site_bytes": max(totals), "coordinates": reports[0]["config"]["trainable_parameters"],
            "revision": reports[0]["config"]["revision"],
            "peak_train_vram_bytes": max(r["summary"]["peak_train_vram_bytes"] for r in reports),
            "train_s": max(r["summary"]["total_train_s"] for r in reports)}, reports[0]["summary"]


def verify(args):
    visible = check_devices(1)
    trial, plan_digest = find_trial(args.campaign, args.run_id)
    root = args.campaign / args.run_id
    source = args.data / trial["task"]
    audit = json.loads((source / trial["kind"] / "audit.json").read_text())
    if manifest_digest(audit) != trial["partition_audit_sha256"]:
        raise ValueError("Unexpected replay assignment")
    evidence, summary = verify_evidence(root, trial, plan_digest, audit)
    evaluator = Evaluation(source / "reference", trial["task"], trial["model"],
                           args.warm / trial["warm"], torch.device("cuda", 0))
    layers = trainable_linears(evaluator.model)
    expected_coordinates = sum(layer.in_features if trial["space"] == "columns"
                               else layer.weight.numel() for layer in layers)
    if (evaluator.public["adapter_sha256"] != trial["public_adapter_sha256"]
            or audit["public_sha256"] != evaluator.audit["public_sha256"]
            or expected_coordinates != evidence["coordinates"]):
        raise ValueError("Evaluation provenance or adapter dimension mismatch")
    state = load_file(root / "node-0/adapter/adapter_model.safetensors")
    evaluator.install(state)
    scores = evaluator.evaluate(root, audit)
    if (scores["raw"]["prediction_sha256"] != summary["prediction_sha256"]
            or any(scores["raw"][key] != value for key, value in summary["validation"].items())):
        raise ValueError("Checkpoint replay differs from the live model")
    receipt = {"status": "verified", "trial": trial, "campaign_sha256": plan_digest,
               "scores": scores, "replay_gpu_uuids": visible, **evidence}
    write_json(root / "verified.json", receipt)
    print(json.dumps({"run_id": args.run_id, "scores": scores, "epsilon": evidence["privacy"]["epsilon"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()

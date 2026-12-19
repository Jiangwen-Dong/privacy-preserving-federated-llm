"""Execute a fixed matrix on idle GPUs. Re-entry only replays completed training or skips verified slots."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from .data import manifest_digest
from .idle_run import launch
from .routing_data import write_json
from .routing_plan import check_plan_sources, open_plan
from .routing_verify import verify_evidence


def check_existing(root, data, trial, digest):
    """A receipt is a pointer to evidence. Reconcile it before skipping any completed work."""
    report = json.loads((root / "verified.json").read_text())
    status = json.loads((root / "training-exit.json").read_text())
    if (report["status"] != "verified" or report["campaign_sha256"] != digest
            or report["trial"] != trial or status["exit_code"] != 0):
        raise ValueError(f"Inconsistent existing receipt for {trial['run_id']}")
    audit = json.loads((data / trial["task"] / trial["kind"] / "audit.json").read_text())
    if manifest_digest(audit) != trial["partition_audit_sha256"]:
        raise ValueError("The partition audit changed after training")
    proof, live = verify_evidence(root, trial, digest, audit)
    if (json.loads(json.dumps(proof)) != {k: report[k] for k in proof}
            or live["prediction_sha256"] != report["scores"]["raw"]["prediction_sha256"]):
        raise ValueError("Existing receipt differs from the saved release")
    for mode in ("raw", "constrained"):
        predictions = json.loads((root / f"{mode}.json").read_text())
        if manifest_digest(predictions) != report["scores"][mode]["prediction_sha256"]:
            raise ValueError("Saved validation results differ from the receipt")


def run_slot(args, trial, digest):
    name = trial["run_id"]
    root = args.campaign / name
    verified = root / "verified.json"
    if verified.exists():
        check_existing(root, args.data, trial, digest)
        return
    nodes = len(trial["sizes"])
    common = ["--campaign", str(args.campaign), "--data", str(args.data),
              "--warm", str(args.warm), "--run-id", name]
    if not root.exists():
        if not os.environ.get("FEDLLM_REVISION"):
            os.environ["FEDLLM_REVISION"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        root.mkdir()
        print(f"Training {name} with {nodes} sites", flush=True)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--max-restarts=0",
                   f"--nproc-per-node={nodes}", "-m", "fedllm.routing_train", *common]
        with (root / "train.log").open("x") as log:
            started = perf_counter()
            status = launch(nodes, command, log=log)
        write_json(root / "training-exit.json", {"exit_code": status, "seconds_including_queue": perf_counter() - started})
        if status:
            raise RuntimeError(f"{name} failed, retained charges and disabled automatic resend")
    result = root / "training-exit.json"
    if not result.exists() or json.loads(result.read_text())["exit_code"]:
        raise RuntimeError(f"Refusing to rerun a claimed slot {name}")
    print(f"Verifying {name}", flush=True)
    with (root / "verify.log").open("a") as log:
        status = launch(1, [sys.executable, "-m", "fedllm.routing_verify", *common], log=log)
    if status or not verified.exists():
        raise RuntimeError(f"Unverified checkpoint for {name}")
    report = json.loads(verified.read_text())
    print(json.dumps({"name": name, "epsilon": report["privacy"]["epsilon"],
                      "raw": report["scores"]["raw"]["macro_f1"],
                      "constrained": report["scores"]["constrained"]["macro_f1"],
                      "bytes": report["sent_payload_bytes"], "train_s": report["train_s"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="Run specific precommitted slots")
    args = parser.parse_args()
    plan = open_plan(args.campaign)
    check_plan_sources(plan, args.data, args.warm)
    if args.only and not set(args.only) <= {t["run_id"] for t in plan["trials"]}:
        raise ValueError("Requested an unplanned slot")
    for trial in plan["trials"]:
        if args.only and trial["run_id"] not in args.only:
            continue
        run_slot(args, trial, manifest_digest(plan))


if __name__ == "__main__":
    main()

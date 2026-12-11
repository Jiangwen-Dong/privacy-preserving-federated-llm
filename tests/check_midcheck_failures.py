"""Run controlled failures on the real three-rank synthetic training sender."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import fedllm.__main__ as training
from fedllm.privacy import PrivacyLedger
from fedllm.release_journal import ReleaseJournal, reconcile

STEPS = 2
DELTA = 1e-5


def worker():
    output = Path(os.environ["FEDLLM_FAULT_EVENTS"])
    original = training.aggregate_update

    def traced(update, mode, rank, *args):
        with (output / f"site-{rank}.jsonl").open("a", encoding="utf-8") as log:
            log.write('"exchange_started"\n')
        result = original(update, mode, rank, *args)
        with (output / f"site-{rank}.jsonl").open("a", encoding="utf-8") as log:
            log.write('"exchange_completed"\n')
        if os.environ["FEDLLM_EXIT_AFTER_EXCHANGE"] == "1" and rank == 0:
            os._exit(73)
        return result

    training.aggregate_update = traced
    training.main()


def launch(root, name, journals, run_id, seed, cap, *, enroll=False, exit_after=False):
    case = root / name
    case.mkdir()
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=3",
        str(Path(__file__).resolve()), "--task", "synthetic", "--mode", "ring", "--device", "cpu",
        "--rounds", "1", "--local-steps", str(STEPS), "--batch-size", "4", "--max-epsilon", "2",
        "--seed", str(seed), "--run-dir", str(case / "output"), "--release-journal", str(journals),
        "--release-run-id", run_id, "--release-max-epsilon", str(cap),
    ]
    if enroll:
        command.append("--init-release-journal")
    environment = {
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": "lo",
        "FEDLLM_FAULT_EVENTS": str(case), "FEDLLM_EXIT_AFTER_EXCHANGE": str(int(exit_after)),
    }
    with (case / "training.log").open("x", encoding="utf-8") as log:
        process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=90)
    if process.returncode == 0 or len(list(case.glob("output/node-*/metrics.json"))) == 3:
        raise AssertionError(f"{name} unexpectedly completed a three-site run")
    events = [
        [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        for path in (case / f"site-{rank}.jsonl" for rank in range(3))
    ]
    return {"exit_code": process.returncode, "events": events, "journals": journal_reports(journals)}


def journal_reports(root):
    return [reconcile(root / f"node-{rank}.sqlite3") for rank in range(3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True)
    privacy = PrivacyLedger(96, 4, 1.0, 1.0, DELTA)
    cap = (privacy.epsilon_after(STEPS) + privacy.epsilon_after(2 * STEPS)) / 2
    interrupted_journals = root / "interrupted-journals"
    interrupted = launch(root, "after-exchange", interrupted_journals, "interrupt", 42, cap,
                         enroll=True, exit_after=True)
    if (interrupted["events"][0] != ["exchange_started", "exchange_completed"]
            or any(row["charged_steps"] != STEPS or row["reservations"] != 1
                   for row in interrupted["journals"])):
        raise AssertionError("The injected exit did not retain all three charges after exchange")
    duplicate = launch(root, "duplicate", interrupted_journals, "interrupt", 42, cap)
    if (any(duplicate["events"]) or duplicate["journals"] != interrupted["journals"]
            or "Release run ID was already claimed" not in (root / "duplicate/training.log").read_text()):
        raise AssertionError("The duplicate attempt was not rejected before sending and charging")

    veto_journals = root / "veto-journals"
    for rank in range(3):
        binding = {"task": "synthetic", "site_rank": rank, "world_size": 3, "data": {"seed": 43, "max_length": 64}}
        journal = ReleaseJournal(veto_journals / f"node-{rank}.sqlite3", binding, privacy, cap, initialize=True)
        if rank == 0:
            journal.begin_run("synthetic-prior-exposure")
            journal.reserve("synthetic-prior-exposure", 1, STEPS, b"test fixture for prior exposure")
    before = journal_reports(veto_journals)
    veto = launch(root, "budget-veto", veto_journals, "veto", 43, cap)
    if (any(veto["events"]) or veto["journals"][0] != before[0]
            or "Cumulative release budget exhausted" not in (root / "budget-veto/training.log").read_text()):
        raise AssertionError("The exhausted site did not veto all model sends")
    veto["journals_before"] = before
    (root / "verified.json").write_text(json.dumps({
        "after_exchange": interrupted, "duplicate_release": duplicate, "budget_veto": veto,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "FEDLLM_FAULT_EVENTS" in os.environ:
        worker()
    else:
        main()

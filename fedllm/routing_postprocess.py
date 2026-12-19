"""Apply a common decoder to verified checkpoints without spending additional training budget."""

import argparse
import json
import sys
from pathlib import Path
from time import monotonic, sleep

from .idle_run import launch
from .routing_plan import LARGE, open_plan


def evaluate(root, run_id, task, size, fixture, *, fusion=False, reference=False):
    variant = f"{task}-{size}"
    folder = root / "beam" / f"{variant}-{run_id}-k4"
    arguments = ["--root", str(root), "--run-id", run_id]
    language_args = ["--fixture", str(fixture)] if task == "banking77" and fixture is not None else []
    def invoke(module, args):
        print(f"{module} {variant} {run_id}", flush=True)
        command = [sys.executable, "-m", f"fedllm.{module}", *arguments, *args]
        if launch(1, command):
            raise RuntimeError(f"{module} failed for {variant} {run_id}")
    if not (folder / "verified.json").is_file():
        check = ["--check-greedy"] if run_id == "public" else []
        invoke("routing_beam", ["--task", task, "--size", size, *check, *language_args])
    if fusion and not (root / "robustness" / f"{run_id}.json").is_file():
        invoke("routing_robustness", [])
    if reference and language_args and not (root / "language" / f"{run_id}-{size}.json").is_file():
        invoke("routing_shift", ["--size", size, *language_args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--follow-seconds", type=int, default=0,
                        help="Wait at most this long per ongoing training slot. Default processes ready slots only.")
    args = parser.parse_args()
    root = args.root.resolve()
    plan = open_plan(root / "campaign")
    for task in ("banking77", "clinc150"):
        for size in ("0.5B", "1.5B"):
            evaluate(root, "public", task, size, args.fixture)
    for trial in plan["trials"]:
        name = trial["run_id"]
        source = root / "campaign" / name
        verified = source / "verified.json"
        deadline = monotonic() + args.follow_seconds
        if args.follow_seconds > 0:
            while not verified.is_file():
                result = source / "training-exit.json"
                if (result.is_file() and json.loads(result.read_text())["exit_code"]) or monotonic() >= deadline:
                    raise RuntimeError(f"Missing successful training for {name}")
                sleep(10)
        if not verified.is_file():
            continue
        if json.loads(verified.read_text())["trial"] != trial:
            raise ValueError("Training receipt is outside the plan")
        size = "1.5B" if trial["model"] == LARGE else "0.5B"
        evaluate(root, name, trial["task"], size, args.fixture, fusion=trial["mode"] == "one-time",
                 reference=trial["arm"] in {"sft", "rloo", "hybrid", "columns", "scale-sft", "scale-rloo"})


if __name__ == "__main__":
    main()

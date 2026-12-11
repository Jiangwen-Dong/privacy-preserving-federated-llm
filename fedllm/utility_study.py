"""Run the staged public Banking77 utility study on idle RTX 3090s."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from .data import DATASET_REVISION, read_benchmark
from .privacy import training_epsilon
from .verify import verify_run

SHARD_SIZES = [3175, 3334, 2713]
DELTA = 1e-5
NOISE_MULTIPLIERS = {32: (0.913, 0.697), 128: (1.362, 0.922)}


def idle_cards():
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    )
    busy = {line.strip() for line in active.splitlines()}
    return {
        int(index): uuid
        for index, uuid, name, memory, utilization in csv.reader(
            inventory.splitlines(), skipinitialspace=True
        )
        if int(index) != 3 and name == "NVIDIA GeForce RTX 3090"
        and memory.isdecimal() and int(memory) <= 16 and utilization == "0"
        and uuid not in busy
    }


def choose_cards(count, *, up_to=False, allowed=None):
    waiting = False
    while True:
        first = idle_cards()
        time.sleep(1)
        second = idle_cards()
        selected = [(index, first[index]) for index in sorted(first)
                    if first[index] == second.get(index) and (allowed is None or index in allowed)]
        if len(selected) >= count or (selected and up_to):
            return selected[:count]
        if not waiting:
            print(f"Waiting for {count} idle RTX 3090s outside physical card 3", flush=True)
            waiting = True
        time.sleep(30)


def run_trial(data_dir, root, name, *, mode="local", nodes=1, batch=32, steps=12,
              lr=0.001, clip=1.0, sigma=1.0, cap=2, seed=42, split="validation",
              control=None, devices=None, public_head=None, freeze_intent_head=False,
              local_timing=False, task="banking77", lora_rank=None, head_only=False, partition_audit=None,
              freeze_lora_a=False, release_journal=None, cumulative_cap=None,
              init_journal=False, max_length=64, compare_local=False, public_head_max_length=None, model_id=None):
    if devices is None:
        devices = choose_cards(nodes)
    indices = [index for index, _ in devices]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuid for _, uuid in devices)}
    output = root / name
    command = [sys.executable]
    if nodes > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nodes}"]
    command += [
        "-m", "fedllm", "--task", task, "--data-dir", str(data_dir), "--run-dir", str(output),
        "--device", "cuda", "--mode", mode, "--seed", str(seed),
        "--rounds", "4", "--local-steps", str(steps), "--batch-size", str(batch),
        "--eval-batch-size", "32", "--eval-split", split, "--lr", str(lr), "--clip", str(clip),
        "--max-length", str(max_length),
    ]
    if nodes == 1:
        command += ["--client-id", "2"]
    if model_id is not None:
        command += ["--model", model_id]
    if public_head is not None:
        command += ["--public-head", str(public_head)]
    if public_head_max_length is not None:
        command += ["--public-head-max-length", str(public_head_max_length)]
    if partition_audit is not None:
        command += ["--partition-audit", str(partition_audit)]
    if freeze_intent_head:
        command += ["--freeze-intent-head"]
    if lora_rank is not None:
        command += ["--lora-rank", str(lora_rank)]
    if head_only:
        command += ["--head-only"]
    if freeze_lora_a:
        command += ["--freeze-lora-a"]
    if release_journal is not None:
        command += ["--release-journal", str(release_journal), "--release-run-id", name,
                    "--release-max-epsilon", str(cumulative_cap)]
        if init_journal:
            command.append("--init-release-journal")
    if local_timing:
        command += ["--local-timing"]
    if compare_local:
        command.append("--compare-local")
    if control is None:
        command += ["--noise-multiplier", str(sigma), "--max-epsilon", str(cap), "--delta", str(DELTA)]
    else:
        command += [control]

    print(f"{name} on physical GPUs {indices}", flush=True)
    log_path = root / f"{name}.log"
    with log_path.open("x", encoding="utf-8") as log:
        started = time.perf_counter()
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        wall_seconds = time.perf_counter() - started
    if process.returncode:
        raise RuntimeError(f"{name} exited with {process.returncode}\n{log_path.read_text()[-5000:]}")

    result = collect_trial(root, name, indices)
    result["process_wall_seconds"] = wall_seconds
    print(json.dumps(result), flush=True)
    return result


def collect_trial(root, name, indices):
    output = root / name
    reports = [
        json.loads((output / f"node-{rank}/metrics.json").read_text()) for rank in range(len(indices))
    ]
    config = reports[0]["config"]
    split = config["eval_split"]
    summaries = [report["summary"] for report in reports]
    benchmark = read_benchmark(Path(config["data_dir"]), config["task"])
    if benchmark.get("partition_kind") == "company_time":
        audit = json.loads(Path(config["partition_audit"]).read_text())
        expected = [sum(audit["site_split_label_counts"][split][report["config"]["shard_id"]]) for report in reports]
    else:
        expected = [benchmark[f"{split}_records"]] * len(reports)
    if [summary["eval_examples"] for summary in summaries] != expected:
        raise ValueError(f"{name} has an unexpected evaluation count")
    privacy = None if config["no_dp"] else verify_run(output)
    control = None
    if config["no_dp"]:
        control = "--clip-only" if config["clip_only"] else "--no-dp"
    return {
        "name": name, "gpus": indices, "mode": config["mode"], "control": control,
        "seed": config["seed"], "split": split, "batch_size": config["batch_size"],
        "steps_per_round": config["local_steps"], "lr": config["lr"], "clip": config["clip"],
        "public_head_sha256": config.get("public_head_sha256"),
        "freeze_intent_head": config.get("freeze_intent_head", False),
        "macro_f1": summaries[0]["mean_macro_f1"], "accuracy": summaries[0]["mean_accuracy"],
        "client_macro_f1": [summary["macro_f1"] for summary in summaries],
        "privacy": privacy, "seconds": max(summary["total_train_s"] for summary in summaries),
        "peak_train_vram_bytes": max(summary["peak_train_vram_bytes"] for summary in summaries),
        "sent_payload_bytes": sum(
            item["sent_payload_bytes"] for report in reports for item in report["rounds"]
        ),
        "max_round_seconds": [
            max(report["rounds"][index]["round_s"] for report in reports)
            for index in range(config["rounds"])
        ],
    }


def run_study(data_dir, root, *, resume=False):
    manifest = json.loads((data_dir / "public/benchmark.json").read_text())
    if (manifest["dataset_revision"] != DATASET_REVISION or manifest["shard_sizes"] != SHARD_SIZES
            or manifest["validation_records"] != 770 or version("dp-accounting") != "0.6.0"):
        raise ValueError("Study requires the planned Banking77 split and dp-accounting 0.6.0")
    for batch, multipliers in NOISE_MULTIPLIERS.items():
        for cap, sigma in zip((2, 4), multipliers, strict=True):
            if max(training_epsilon(n, batch, sigma, 3072 // batch, DELTA) for n in SHARD_SIZES) > cap:
                raise ValueError("Planned noise multiplier exceeds ε cap")

    if resume:
        study = json.loads((root / "study.json").read_text())
        if study["status"] != "running":
            raise ValueError("Resume requires a study with status running")
    else:
        root.mkdir(parents=True, exist_ok=False)
        study = {"status": "running", "trials": []}
    completed = {result["name"]: result for result in study["trials"]}

    def save():
        temporary = root / "study.json.tmp"
        temporary.write_text(json.dumps(study, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "study.json")

    def record(result):
        completed[result["name"]] = result
        study["trials"].append(result)
        save()
        return result

    def trial(name, **settings):
        if name in completed:
            return completed[name]
        return record(run_trial(data_dir, root, name, **settings))

    ordinary = trial("diagnostic-ordinary", control="--no-dp")
    clipped = trial("diagnostic-clip-1", control="--clip-only")
    trial("diagnostic-dp")
    threshold = 0.8 * ordinary["macro_f1"]
    candidates = [clipped]
    if clipped["macro_f1"] < threshold:
        for clip in (0.1, 10):
            candidates.append(trial(f"diagnostic-clip-{clip}", clip=clip, control="--clip-only"))
    qualifying = [result["clip"] for result in candidates if result["macro_f1"] >= threshold]
    if not qualifying:
        study["status"] = "clipping_gate_missed"
        save()
        return
    clip = min(qualifying)
    study["selected_clip"] = clip
    recipes = {
        f"screen-b{batch}-lr{lr}": {
            "batch": batch, "steps": 768 // batch, "lr": lr, "clip": clip,
            "sigma": NOISE_MULTIPLIERS[batch][0],
        }
        for batch, lr in ((32, 0.001), (128, 0.001), (128, 0.003))
    }
    pending = [name for name in recipes if name not in completed]
    while pending:
        cards = choose_cards(min(3, len(pending)), up_to=True)
        with ThreadPoolExecutor(max_workers=len(cards)) as executor:
            futures = [
                executor.submit(run_trial, data_dir, root, name, devices=[card], **recipes[name])
                for name, card in zip(pending, cards)
            ]
            for future in futures:
                record(future.result())
        pending = pending[len(cards):]
    screened = [completed[name] for name in recipes]
    winner = min(screened, key=lambda result: (-result["macro_f1"], result["lr"], result["batch_size"]))
    batch = winner["batch_size"]
    recipe = {"batch": batch, "steps": winner["steps_per_round"], "lr": winner["lr"], "clip": clip}
    study["selected_recipe"] = recipe
    for cap, sigma in zip((2, 4), NOISE_MULTIPLIERS[batch], strict=True):
        ring = trial(f"validation-ring-e{cap}", mode="ring", nodes=3, cap=cap, sigma=sigma, **recipe)
        if ring["macro_f1"] >= 0.25:
            break
    else:
        study["status"] = "utility_gate_missed"
        save()
        return

    study["selected_budget"] = cap
    for seed in (42, 43, 44):
        for mode in ("local", "central", "ring"):
            trial(f"test-{mode}-dp-{seed}", mode=mode, nodes=3, seed=seed, split="test",
                  cap=cap, sigma=sigma, **recipe)
        trial(f"test-ring-public-{seed}", mode="ring", nodes=3, seed=seed, split="test",
              control="--no-dp", **recipe)
    study["status"] = "complete"
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse completed trials in a running study.")
    args = parser.parse_args()
    run_study(args.data_dir, args.run_dir, resume=args.resume)


if __name__ == "__main__":
    main()

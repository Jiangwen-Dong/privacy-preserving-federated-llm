"""Isolate a further public SFT epoch from the effect of a typing perturbation."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from fedllm.data import MODEL_ID, manifest_digest, read_records
from fedllm.distill import fit_public
from fedllm.idle_run import check_devices
from fedllm.one_time import adapter_digest
from fedllm.prepare import text_key
from fedllm.routing_data import TASKS, write_json
from fedllm.routing_distill import RECIPE, evaluation_data, public_anchors, read, score_model, timed
from fedllm.routing_eval import Evaluation
from fedllm.routing_plan import LARGE, REFERENCE_AUDITS
from fedllm.routing_repair import apply, omit
from fedllm.routing_stress import transpose, validation
from fedllm.routing_train import snapshot


def control_inputs(public, evaluation, classes):
    altered, receipt = public_anchors(public, evaluation, classes)
    if altered != apply(public, transpose):
        raise ValueError("Keep all public prompts in the same order across conditions")
    keys = {text_key(r["text"]) for r in public}
    counts = {k: sum(text_key(fn(r["text"])) in keys for r in evaluation)
              for k, fn in (("clean", str), ("typo", transpose), ("deletion", omit))}
    if counts["clean"] or len(keys) != len(public):
        raise ValueError("Clean continuation has duplicate or overlapping records")
    return altered, {"original_sha256": manifest_digest(public), "augmented": receipt,
                     "evaluation_matches_to_original": counts}


def run(args):
    devices = check_devices(1)
    task, size, root = args.task, args.size, args.root
    variant = f"{task}-{size}"
    source = root / "data" / task / "reference"
    warm = root / "warm" / variant
    evaluation, names = validation(root, task)
    model_id = MODEL_ID if size == "0.5B" else LARGE
    actor = Evaluation(source, task, model_id, warm, torch.device("cuda", 0))
    expected = read(root / "baseline" / variant / "verified.json")
    start = actor.public["adapter_sha256"]
    if manifest_digest(actor.audit) != REFERENCE_AUDITS[task] or start != expected["public_adapter_sha256"]:
        raise ValueError("Unrecognized public input")
    clean = read_records(source / "public/calibration.jsonl", actor.audit["public_sha256"]["calibration"])
    altered, info = control_inputs(clean, evaluation, len(names))
    folder = args.output / variant
    folder.mkdir(exist_ok=False, parents=True)
    datasets = evaluation_data(actor, evaluation, task)
    result = {"variant": variant, "initial": start, "info": info, "models": {}, "gpu_uuids": devices,
              "recipe": RECIPE, "revision": os.environ.get("FEDLLM_REVISION")}
    for arm, prompts in (("start", None), ("clean", clean), ("swap", altered)):
        actor.install(actor.start)
        entry = {"initial": start, "steps": 0, "adapter_sha256": start}
        if prompts is not None:
            data = actor.codec.encode(prompts)
            steps, cost = timed(lambda: fit_public(actor.model, actor.codec, data, **RECIPE))
            path = folder / f"{arm}.safetensors"
            state = snapshot(actor.model)
            save_file(state, path)
            restored = load_file(path)
            actor.install(restored)
            digest = adapter_digest(restored)
            if digest == start or digest != adapter_digest(state):
                raise ValueError("Failed to change or reload the public adapter")
            entry.update(training=cost, adapter_sha256=digest, steps=steps)
        baseline = expected["scores"]["raw"] if arm == "start" else None
        scores, elapsed = timed(lambda: score_model(actor, datasets, folder, arm, expected=baseline))
        entry.update(scores=scores, inference=elapsed)
        result["models"][arm] = entry
        print(json.dumps({"variant": variant, "arm": arm, "raw": scores["raw"]["macro_f1"],
                          "beam4": scores["beam4"]["macro_f1"]}), flush=True)
    write_json(folder / "complete.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

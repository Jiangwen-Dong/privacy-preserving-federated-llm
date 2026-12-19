"""Postprocess released one-time states with a larger shared model on public prompts.

This is a sequential single-host experiment, not an authenticated transport.
Only a public calibration pass changes model parameters. No site data is needed.
"""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from .causal import IntentTrie, predict
from .data import MODEL_ID, manifest_digest, read_records
from .distill import ENTRY, Replies, ReplyRound, consensus, fit_public
from .idle_run import check_devices
from .one_time import adapter_digest
from .prepare import text_key
from .routing_beam import beam_decode, infer
from .routing_data import TASKS, write_json
from .routing_eval import Evaluation, score_predictions
from .routing_plan import LARGE, REFERENCE_AUDITS, find_trial, settings
from .routing_repair import apply, omit
from .routing_robustness import threshold_split
from .routing_stress import PER_LABEL, transpose, validation
from .routing_train import snapshot
from .routing_verify import verify_evidence

RECIPE = dict(batch=16, microbatch=4, lr=.0001, seed=42)
MODES = ("raw", "beam4", "typo", "deletion")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def public_anchors(calibration, evaluation, classes):
    """Build the same public inputs for all arms, dropping ambiguous and overlapping rows."""
    if Counter(item["label"] for item in calibration) != {k: 10 for k in range(classes)}:
        raise ValueError("Expected the ten-shot public calibration corpus")
    candidates = apply(calibration, transpose)
    keys = [text_key(row["text"]) for row in candidates]
    frequency = Counter(keys)
    excluded = {text_key(transform(row["text"])) for row in evaluation
                for transform in (str, transpose, omit)}
    keep = [i for i, key in enumerate(keys) if frequency[key] == 1 and key not in excluded]
    prompts = [candidates[i] for i in keep]
    if {r["label"] for r in prompts} != set(range(classes)):
        raise ValueError("The public prompts must include every intent")
    return prompts, {"original": len(calibration), "count": len(prompts),
                     "changed": sum(calibration[i] != candidates[i] for i in keep),
                     "overlaps": sum(key in excluded for key in keys),
                     "duplicate_rows": sum(frequency[key] > 1 for key in keys),
                     "sha256": manifest_digest(prompts)}


def inputs(root, task, repeat):
    run_id = f"{task}-once-{repeat}"
    trial, digest = find_trial(root / "campaign", run_id)
    source = root / "data" / task / "reference"
    audit = read(source / "audit.json")
    if (manifest_digest(audit) != REFERENCE_AUDITS[task] or trial["task"] != task
            or trial["arm"] != "once" or trial["seed"] != repeat or len(trial["sizes"]) != 3
            or trial["sizes"] != audit["shard_sizes"] or trial["partition_audit_sha256"] != manifest_digest(audit)
            or any(trial[k] != v for k, v in settings("once").items())):
        raise ValueError("Expected a three-site one-time reference run")
    folder = root / "campaign" / run_id
    receipt = read(folder / "verified.json")
    proof, _ = verify_evidence(folder, trial, digest, audit)
    if (receipt["status"] != "verified" or receipt["trial"] != trial or receipt["campaign_sha256"] != digest
            or {k: receipt[k] for k in proof} != json.loads(json.dumps(proof))):
        raise ValueError("Released states could not be matched to their reservations")
    evaluation, names = validation(root, task)
    calibration = read_records(source / "public/calibration.jsonl", audit["public_sha256"]["calibration"])
    anchors, metadata = public_anchors(calibration, evaluation, len(names))
    return trial, digest, names, anchors, evaluation, metadata


@torch.no_grad()
def reply(evaluator, prompts):
    """Return only IDs and pair-normalized weights. No prompt text appears in the packet."""
    codec, device = evaluator.codec, evaluator.device
    answers = codec.answers.to(device)
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device)
    results, weights = [], []
    for batch in torch.arange(len(prompts)).split(32):
        ids, mask = prompts[batch][:2]
        first, score, second, alternate = beam_decode(
            evaluator.model, ids.to(device), mask.to(device), answers, trie,
            codec.eos, codec.pad, beams=4, runner_up=True)
        results.append(torch.stack((first, second), dim=1).cpu())
        weights.append((score - alternate).sigmoid().cpu())
    return Replies(torch.cat(results), torch.cat(weights))


def exchange(directory, report, stage, anchors, names, answers, senders, receivers):
    spec = ReplyRound.for_public(anchors, names, report["run_id"], stage, senders)
    if len(answers) != senders:
        raise ValueError("Incomplete public exchange")
    paths, hashes = [], {}
    for i, batch in enumerate(answers):
        packet = spec.encode(i, batch)
        path = directory / f"{stage}-{i}.bin"
        with path.open("xb") as file:
            file.write(packet)
        hashes[i] = sha256(packet).hexdigest()
        paths.append(path)
    received = spec.receive([(i, p.read_bytes()) for i, p in enumerate(paths)], hashes)
    suggestions, dropped = consensus(received, len(names))
    report["messages"][stage] = {
        "context": spec.context, "sha256": hashes, "senders": senders, "receivers": receivers,
        "content_bytes": senders * receivers * ENTRY.size * len(anchors),
        "packet_bytes": sum(p.stat().st_size for p in paths) * receivers,
        "mean_mass_removed": float(dropped.mean()), "max_mass_removed": float(dropped.max())}
    return suggestions


def timed(callback):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = perf_counter()
    result = callback()
    torch.cuda.synchronize()
    return result, {"seconds": perf_counter() - before, "allocated_bytes": torch.cuda.max_memory_allocated()}


def evaluation_data(evaluator, evaluation, task):
    train_cutoff = threshold_split(evaluation, per_label=PER_LABEL[task])
    held = [r for r, fit in zip(evaluation, train_cutoff, strict=True) if not fit]
    return {"raw": evaluator.validation, "beam4": evaluator.validation,
            "typo": evaluator.codec.encode(apply(held, transpose)),
            "deletion": evaluator.codec.encode(apply(held, omit))}


def score_model(evaluator, datasets, folder, key, *, expected=None):
    results = {}
    for name in MODES:
        data = datasets[name]
        if name == "raw":
            labels = predict(evaluator.model, evaluator.codec, data, evaluator.device)
        else:
            labels = infer(evaluator, data, 4)
        scores = score_predictions(data.tensors[-1], labels, evaluator.audit, evaluator.audit)
        if name == "raw" and expected is not None and scores != expected:
            raise ValueError("Initial model failed to replay its public scores")
        if name != "raw" and scores["validity"] != 1.:
            raise ValueError("Beam search returned an invalid intent")
        write_json(folder / f"{key}-{name}.json", labels.tolist())
        results[name] = scores
    return results


def experiment(args):
    devices = check_devices(1)
    task, root = args.task, args.root
    trial, digest, names, anchors, evaluation, metadata = inputs(root, task, args.repeat)
    run_id = trial["run_id"]
    source = root / "data" / task / "reference"
    folder = root / "campaign" / run_id
    public = read(root / "baseline" / f"{task}-1.5B" / "verified.json")
    local = read(root / "robustness" / f"{run_id}.json")
    if local["run_id"] != run_id or len(local["results"]["local"]) != 3:
        raise ValueError("Missing three independent local baselines")
    device = torch.device("cuda", 0)
    small = Evaluation(source, task, MODEL_ID, root / "warm" / f"{task}-0.5B", device)
    shared = Evaluation(source, task, LARGE, root / "warm" / f"{task}-1.5B", device)
    if (small.public["adapter_sha256"] != trial["public_adapter_sha256"]
            or shared.public["adapter_sha256"] != public["public_adapter_sha256"]
            or small.benchmark != shared.benchmark or manifest_digest(small.benchmark) != trial["benchmark_sha256"]):
        raise ValueError("Unexpected public model or label schema")
    states = [load_file(folder / f"node-{i}/local.safetensors") for i in range(3)]
    out = args.output / run_id
    out.mkdir(exist_ok=False, parents=True)
    report = {"run_id": run_id, "task": task, "repeat": args.repeat, "campaign_sha256": digest,
              "gpu_uuids": devices, "public_fit_only": True, "recipe": RECIPE, "anchors": metadata,
              "revision": os.environ.get("FEDLLM_REVISION"), "messages": {}, "models": {}, "reply_cost": {}}
    datasets = {model: evaluation_data(model, evaluation, task) for model in (small, shared)}
    encoded = {model: model.codec.encode(anchors) for model in (small, shared)}

    def evaluate(model, tag, initial, teacher=None, *, expected=None):
        model.install(initial)
        control = adapter_digest(initial)
        info = {"initial": control}
        if expected is None:
            steps, cost = timed(lambda: fit_public(model.model, model.codec, encoded[model], teacher, **RECIPE))
            state = snapshot(model.model)
            path = out / f"{tag}.safetensors"
            save_file(state, path)
            restored = load_file(path)
            model.install(restored)
            actual = adapter_digest(restored)
            if control == actual or adapter_digest(state) != actual:
                raise ValueError("Public adaptation or checkpoint reload failed")
            info.update(steps=steps, training=cost, adapter_sha256=actual)
        else:
            info.update(steps=0, adapter_sha256=control)
        results, elapsed = timed(lambda: score_model(model, datasets[model], out, tag, expected=expected))
        info.update(scores=results, inference=elapsed)
        report["models"][tag] = info
        print(run_id, tag, "macro-F1", results["raw"]["macro_f1"], flush=True)

    def send(model, tag):
        batch, cost = timed(lambda: reply(model, encoded[model]))
        report["reply_cost"][tag] = cost
        return batch

    public_reply = send(small, "public")
    local_replies = []
    for i, state in enumerate(states):
        tag = f"site{i}-start"
        evaluate(small, tag, state, expected=local["results"]["local"][i])
        local_replies.append(send(small, tag))
    evaluate(shared, "shared-start", shared.start, expected=public["scores"]["raw"])

    feedback = {"gold": None}
    for name, replies in (("down", None), ("public", [public_reply] * 3), ("both", local_replies)):
        teacher = None if replies is None else exchange(out, report, f"up-{name}", anchors, names, replies, 3, 1)
        tag = f"shared-{name}"
        evaluate(shared, tag, shared.start, teacher)
        feedback[name] = exchange(out, report, f"down-{name}", anchors, names, [send(shared, tag)], 1, 3)

    for i, state in enumerate(states):
        for name, teacher in feedback.items():
            evaluate(small, f"site{i}-{name}", state, teacher)

    report["status"] = "complete"
    write_json(out / "complete.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--repeat", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()

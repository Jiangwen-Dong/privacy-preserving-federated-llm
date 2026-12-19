"""Export and exercise a small, offline routing handoff using public demonstration inputs only."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load

from .causal import IntentTrie, RoutingCodec, build_generator
from .data import MODEL_REVISIONS, manifest_digest, read_records
from .idle_run import check_devices
from .one_time import adapter_digest
from .prepare import CLINC150_SOURCE_SHA256
from .public_sft import install_generator
from .routing_beam import beam_decode
from .routing_data import TASKS, write_json
from .routing_eval import Evaluation
from .routing_plan import REFERENCE_AUDITS, find_trial, open_plan
from .routing_robustness import threshold_split
from .routing_verify import verify_evidence

BEAMS = 4


@torch.no_grad()
def decide(model, codec, dataset, device):
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device)
    answers = codec.answers.to(device)
    lengths = answers.ne(codec.pad).sum(1)
    predictions, confidence = [], []
    for batch in torch.arange(len(dataset)).split(32):
        ids, mask, _, _ = dataset[batch]
        predicted, logp = beam_decode(model, ids.to(device), mask.to(device), answers, trie,
                                      codec.eos, codec.pad, beams=BEAMS)
        predictions.append(predicted.cpu())
        confidence.append((logp / lengths[predicted]).exp().cpu())
    return torch.cat(predictions), torch.cat(confidence)


def select_cutoff(confidence, calibration):
    values = confidence[calibration]
    if (not len(values) or calibration.all() or not values.isfinite().all()
            or (values <= 0).any() or (values > 1).any()):
        raise ValueError("Invalid public threshold calibration")
    return float(values.topk(math.ceil(.8 * len(values))).values[-1])


def export(args):
    root = args.root
    plan = open_plan(root / "campaign")
    trial, identity = find_trial(root / "campaign", args.run_id)
    if trial["kind"] != "reference":
        raise ValueError("Select a reference-partition model")
    task = trial["task"]
    source = root / "data" / task / "reference"
    folder = root / "campaign" / args.run_id
    receipt = json.loads((folder / "verified.json").read_text())
    audit = json.loads((source / "audit.json").read_text())
    if (receipt["trial"] != trial or receipt["campaign_sha256"] != identity or receipt["status"] != "verified"
            or manifest_digest(audit) != REFERENCE_AUDITS[task]):
        raise ValueError("A verified source handoff is required")
    proof, _ = verify_evidence(folder, trial, identity, audit)
    if json.loads(json.dumps(proof)) != {k: receipt[k] for k in proof}:
        raise ValueError("Source evidence changed")
    evaluator = Evaluation(source, task, trial["model"], root / "warm" / trial["warm"], torch.device("cuda", 0))
    payload = (folder / "node-0/adapter/adapter_model.safetensors").read_bytes()
    if hashlib.sha256(payload).hexdigest() != proof["checkpoint_sha256"][0]:
        raise ValueError("Checkpoint identity changed")
    evaluator.install(load(payload))
    predicted, scores = decide(evaluator.model, evaluator.codec, evaluator.validation, evaluator.device)
    beam = root / "beam" / f"{trial['warm']}-{args.run_id}-k{BEAMS}"
    prior = json.loads((beam / "verified.json").read_text())
    if (prior["adapter_sha256"] != proof["adapter_sha256"]
            or prior["validation"]["prediction_sha256"] != manifest_digest(predicted.tolist())):
        raise ValueError("Beam replay must reproduce its original prediction vector")
    rows = read_records(source / "public/validation.jsonl", audit["public_sha256"]["validation"])
    calibration = threshold_split(rows, per_label=20 if task == "clinc150" else 10)
    threshold = select_cutoff(scores, calibration)
    selected = (scores >= threshold) & ~calibration
    correct = predicted.eq(evaluator.validation.tensors[-1])
    evidence = {"calibration": int(calibration.sum()), "in_scope": int((~calibration).sum()),
                "accepted": int(selected.sum()), "accepted_correct": int((correct & selected).sum()),
                "forced_correct": int((correct & ~calibration).sum()), "threshold": threshold}
    if task == "clinc150":
        if args.clinc_source is None:
            raise ValueError("Requires the publisher's CLINC validation source")
        raw = args.clinc_source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != CLINC150_SOURCE_SHA256:
            raise ValueError("Unrecognized CLINC release")
        examples = json.loads(raw)["oos_val"]
        if len(examples) != 100 or any(label != "oos" for _, label in examples):
            raise ValueError("Unexpected out-of-scope cohort")
        unseen = evaluator.codec.encode([{"text": text, "label": 0} for text, _ in examples])
        _, unseen_scores = decide(evaluator.model, evaluator.codec, unseen, evaluator.device)
        evidence.update(out_of_scope=len(examples), false_accepted=int((unseen_scores >= threshold).sum()))
    manifest = {"schema": 1, "purpose": "public routing demonstration", "model": trial["model"],
                "model_revision": trial["model_revision"], "labels": evaluator.benchmark["label_names"],
                "codec_sha256": manifest_digest(evaluator.codec.spec), "task": task,
                "decoder": "beam4-geometric-mean", "threshold": threshold, "run_id": args.run_id,
                "checkpoint_sha256": proof["checkpoint_sha256"][0], "adapter_sha256": proof["adapter_sha256"],
                "campaign_sha256": identity, "revision": proof["revision"],
                "record_dp": {"delta": plan["delta"], "run_epsilon": proof["privacy"]["epsilon"],
                              "whole_plan_epsilon": plan["planned_epsilon"]}}
    bundle = args.output / "bundle"
    bundle.mkdir(exist_ok=False, parents=True)
    (bundle / "adapter.safetensors").write_bytes(payload)
    write_json(bundle / "manifest.json", manifest)
    evidence["manifest_sha256"] = hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest()
    write_json(args.output / "evidence.json", evidence)
    print(json.dumps(evidence))


def read_bundle(bundle, expected):
    raw = (bundle / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Bundle manifest differs from the expected handoff")
    spec = json.loads(raw)
    if (spec["schema"] != 1 or spec["task"] not in TASKS or spec["model"] not in MODEL_REVISIONS
            or MODEL_REVISIONS[spec["model"]] != spec["model_revision"]
            or spec["decoder"] != "beam4-geometric-mean" or not 0 < spec["threshold"] <= 1
            or not 0 < spec["record_dp"]["run_epsilon"] <= spec["record_dp"]["whole_plan_epsilon"] <= 2
            or spec["record_dp"]["delta"] != 1e-5):
        raise ValueError("Unsupported or unbudgeted model handoff")
    payload = (bundle / "adapter.safetensors").read_bytes()
    if hashlib.sha256(payload).hexdigest() != spec["checkpoint_sha256"]:
        raise ValueError("Bundle checkpoint checksum mismatch")
    weights = load(payload)
    if adapter_digest(weights) != spec["adapter_sha256"]:
        raise ValueError("Unexpected adapter tensor digest")
    return spec, weights


def parse_request(line, reserved):
    request = json.loads(line)
    if not isinstance(request, dict) or set(request) != {"text"} or not isinstance(request["text"], str):
        raise ValueError("Expected a single text field")
    text = request["text"].strip()
    if not text or len(text) > 2048 or any(token in text for token in reserved):
        raise ValueError("Invalid input")
    return text


def respond(index, score, spec):
    if not math.isfinite(score) or not spec["threshold"] <= score <= 1:
        return {"action": "review", "intent": None}
    return {"action": "route", "intent": spec["labels"][index]}


def predict(args):
    # The serving path needs only the two bundle files and the pinned public model cache.
    spec, weights = read_bundle(args.bundle, args.manifest_sha256)
    device = torch.device("cuda", 0)
    codec = RoutingCodec(spec["model"], spec["task"], spec["labels"])
    if manifest_digest(codec.spec) != spec["codec_sha256"]:
        raise ValueError("Tokenizer, label names or chat template mismatch")
    model = build_generator(spec["model"], device)
    install_generator(model, weights)
    for line in sys.stdin:
        try:
            text = parse_request(line, codec.tokenizer.all_special_tokens)
            encoded = codec.encode([{"text": text, "label": 0}])
        except (TypeError, ValueError):
            decision = {"action": "review", "intent": None}
        else:
            index, score = decide(model, codec, encoded, device)
            decision = respond(int(index[0]), float(score[0]), spec)
        print(json.dumps(decision), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    package = modes.add_parser("export")
    package.add_argument("--root", type=Path, required=True)
    package.add_argument("--run-id", required=True)
    package.add_argument("--output", type=Path, required=True)
    package.add_argument("--clinc-source", type=Path)
    inference = modes.add_parser("predict")
    inference.add_argument("--bundle", type=Path, required=True)
    inference.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    check_devices(1)
    if args.action == "export":
        export(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()

"""Postprocess public validation predictions and previously released DP adapters only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .causal import IntentTrie, decode, intent_ids, predict, response_logprobs
from .data import MODEL_ID, manifest_digest, read_records
from .idle_run import check_devices
from .one_time import adapter_digest
from .prepare import CLINC150_SOURCE_SHA256, text_key
from .routing_data import write_json
from .routing_eval import Evaluation, score_predictions
from .routing_plan import REFERENCE_AUDITS, find_trial
from .routing_verify import verify_evidence

SUPPORT_INTENTS = ("compromised_card", "card_payment_not_recognised", "cash_withdrawal_not_recognised",
                   "direct_debit_payment_not_recognised", "lost_or_stolen_card", "lost_or_stolen_phone")


def support_subset(labels, predictions, names):
    selected = torch.tensor([names.index(intent) for intent in SUPPORT_INTENTS])
    positive = torch.isin(labels, selected)
    referred = torch.isin(predictions, selected)
    return {"cases": int(positive.sum()), "others": int((~positive).sum()),
            "correct": int((positive & labels.eq(predictions)).sum()),
            "referred": int((positive & referred).sum()), "false_referrals": int((~positive & referred).sum())}


def blended_state(states, counts):
    if (not states or len(states) != len(counts) or min(counts) < 0 or sum(counts) <= 0
            or any(s.keys() != states[0].keys() for s in states)):
        raise ValueError("Expected aligned states and nonnegative weights")
    result = {}
    for key, base in states[0].items():
        if ".lora_A." in key:
            if any(not torch.equal(s[key], base) for s in states):
                raise ValueError("Public factors differ")
            result[key] = base
        elif ".lora_B." in key:
            result[key] = sum(s[key].double() * c for s, c in zip(states, counts, strict=True)).div(sum(counts)).float()
        else:
            raise ValueError("Unexpected adapter key")
    return result


def fusion(evaluator, directory, trial):
    nodes = len(trial["sizes"])
    if trial["mode"] != "one-time" or nodes != 3:
        raise ValueError("Fusion ablation expects three released site states")
    states = [load_file(directory / f"node-{i}/local.safetensors") for i in range(nodes)]
    federated = load_file(directory / "node-0/adapter/adapter_model.safetensors")
    reference = blended_state(states, [1] * nodes)
    torch.testing.assert_close(federated, reference, rtol=1e-5, atol=1e-7)

    def score(state):
        evaluator.install(state)
        predictions = predict(evaluator.model, evaluator.codec, evaluator.validation, evaluator.device)
        return score_predictions(evaluator.validation.tensors[-1], predictions, evaluator.audit, evaluator.audit)

    return {"local": [score(state) for state in states],
            "weighted": score(blended_state(states, trial["sizes"])),
            "without_site": [score(blended_state(states, [int(site != omit) for site in range(nodes)]))
                             for omit in range(nodes)]}


def threshold_split(rows, *, per_label=20):
    """Use half the in-scope requests per intent for calibration and reserve the rest."""
    if per_label < 2 or per_label % 2:
        raise ValueError("Expected an even validation count per intent")
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["label"], []).append(index)
    mask = torch.zeros(len(rows), dtype=torch.bool)
    for indices in groups.values():
        if len(indices) != per_label:
            raise ValueError("Unexpected validation count per intent")
        ranked = sorted(indices, key=lambda i: hashlib.sha256(text_key(rows[i]["text"]).encode()).digest())
        mask[ranked[:per_label // 2]] = True
    return mask


@torch.no_grad()
def confidence(evaluator, data):
    """Score each constrained prediction under the original unmasked language model."""
    model, device, codec = evaluator.model, evaluator.device, evaluator.codec
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device)
    names = codec.answers.to(device)
    probabilities = []
    predictions = []
    for indices in torch.arange(len(data)).split(32):
        prompts, mask, _, _ = data[indices]
        prompts, mask = prompts.to(device), mask.to(device)
        tokens, active = decode(model, prompts, mask, names.shape[1], codec.eos, codec.pad, trie=trie)
        scores = response_logprobs(model, prompts, mask, tokens, active)
        probabilities.append((scores.sum(1) / active.sum(1)).exp().cpu())
        predictions.append(intent_ids(tokens, names).cpu())
    result = torch.cat(probabilities)
    ids = torch.cat(predictions)
    if not result.isfinite().all() or (ids == len(names)).any():
        raise ValueError("Expected a finite score and valid constrained intent")
    return result, ids


def open_set(evaluator, source, data, predictions_dir, receipt):
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != CLINC150_SOURCE_SHA256:
        raise ValueError("Unrecognized CLINC source")
    unseen = json.loads(payload)["oos_val"]
    keys = {text_key(text) for text, label in unseen if label == "oos"}
    if len(keys) != len(unseen) or len(keys) != 100:
        raise ValueError("Unexpected out-of-scope validation cohort")
    rows = read_records(data / "public/validation.jsonl", evaluator.audit["public_sha256"]["validation"])
    if not keys.isdisjoint({text_key(row["text"]) for row in rows}):
        raise ValueError("Out-of-scope overlap")
    # A dummy target satisfies the input tensor schema. No gold token is fed into decoding.
    oos = evaluator.codec.encode([{"text": text, "label": 0} for text, _ in unseen])
    calibration = threshold_split(rows)
    values, constrained = confidence(evaluator, evaluator.validation)
    if manifest_digest(constrained.tolist()) != receipt["scores"]["constrained"]["prediction_sha256"]:
        raise ValueError("In-scope constrained replay changed")
    raw = json.loads((predictions_dir / "raw.json").read_text())
    if manifest_digest(raw) != receipt["scores"]["raw"]["prediction_sha256"]:
        raise ValueError("In-scope raw prediction mismatch")
    raw = torch.tensor(raw)
    oos_values, _ = confidence(evaluator, oos)
    oos_raw = predict(evaluator.model, evaluator.codec, oos, evaluator.device)
    keep = math.ceil(.8 * calibration.sum().item())
    cutoff = values[calibration].topk(keep).values[-1]
    labels = evaluator.validation.tensors[-1]
    classes = len(evaluator.codec.answers)

    def evaluate(predictions, accept, false_accept):
        selected = ~calibration & accept
        total = int((~calibration).sum())
        return {"in_scope": total, "accepted": int(selected.sum()),
                "accepted_correct": int((selected & predictions.eq(labels)).sum()),
                "out_of_scope": len(unseen), "false_accepted": int(false_accept.sum())}

    return {"threshold": float(cutoff), "calibration": int(calibration.sum()),
            "forced": evaluate(constrained, constrained < classes, oos_values >= 0),
            "raw_valid": evaluate(raw, raw < classes, oos_raw < classes),
            "confidence": evaluate(constrained, values >= cutoff, oos_values >= cutoff)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent of data, warm, baseline and campaign")
    parser.add_argument("--run-id", required=True, help="Use public-clinc150 for the public open-set baseline")
    parser.add_argument("--clinc-source", type=Path)
    args = parser.parse_args()
    devices = check_devices(1)
    root = args.root
    if args.run_id == "public-clinc150":
        task = "clinc150"
        trial = None
        folder = root / "baseline/clinc150-0.5B"
    else:
        trial, plan = find_trial(root / "campaign", args.run_id)
        if trial["model"] != MODEL_ID or trial["kind"] != "reference":
            raise ValueError("This comparison uses the reference 0.5B models")
        task = trial["task"]
        folder = root / "campaign" / args.run_id
    receipt = json.loads((folder / "verified.json").read_text())
    reference = root / "data" / task / "reference"
    evaluator = Evaluation(reference, task, MODEL_ID, root / "warm" / f"{task}-0.5B", torch.device("cuda", 0))
    if manifest_digest(evaluator.audit) != REFERENCE_AUDITS[task]:
        raise ValueError("Unreviewed reference data")
    if trial is None:
        if adapter_digest(evaluator.start) != receipt["public_adapter_sha256"]:
            raise ValueError("Unexpected public model")
    else:
        proof, _ = verify_evidence(folder, trial, plan, evaluator.audit)
        if receipt["adapter_sha256"] != proof["adapter_sha256"] or receipt["trial"] != trial:
            raise ValueError("Unexpected federated checkpoint")
        evaluator.install(load_file(folder / "node-0/adapter/adapter_model.safetensors"))
    output = root / "robustness"
    output.mkdir(exist_ok=True)
    if trial is not None and trial["mode"] == "one-time":
        result = fusion(evaluator, folder, trial)
    elif task == "clinc150" and args.clinc_source:
        result = open_set(evaluator, args.clinc_source, reference, folder, receipt)
    else:
        raise ValueError("Specify a one-time run or CLINC150 with its pinned source")
    report = {"run_id": args.run_id, "device_uuids": devices, "results": result}
    write_json(output / f"{args.run_id}.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

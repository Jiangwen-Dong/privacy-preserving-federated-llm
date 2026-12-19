"""Measure review, text corruption and cross-corpus transfer on public validation traffic."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from .data import MODEL_ID, manifest_digest, read_benchmark, read_records
from .idle_run import check_devices
from .one_time import adapter_digest
from .prepare import CLINC150_SOURCE_SHA256, text_key
from .routing_data import TASKS, write_json
from .routing_eval import Evaluation
from .routing_plan import LARGE, REFERENCE_AUDITS, find_trial
from .routing_robustness import threshold_split
from .routing_service import BEAMS, decide, parse_request, respond, select_cutoff
from .routing_verify import verify_evidence

CORRESPONDENCES = {
    "change_pin": "pin_change",
    "declined_card_payment": "card_declined",
    "lost_or_stolen_card": "report_lost_card",
    "exchange_rate": "exchange_rate",
}
UNRELATED = {"alarm", "weather", "recipe", "play_music", "next_holiday", "book_hotel", "car_rental",
             "calories", "smart_home", "restaurant_reservation"}
PER_LABEL = {"banking77": 10, "clinc150": 20}


def key(text):
    return hashlib.sha256(text_key(text).encode()).digest()


def transpose(text):
    """Swap adjacent different interior letters of one English word if possible."""
    positions = [i for word in re.finditer(r"[A-Za-z]{4,}", text)
                 for i in range(word.start() + 1, word.end() - 2) if text[i].lower() != text[i+1].lower()]
    if not positions:
        return text
    j = positions[int.from_bytes(key(text)[:8], "big") % len(positions)]
    return text[:j] + text[j+1] + text[j] + text[j+2:]


def validation(root, task):
    source = root / "data" / task / "reference"
    audit = json.loads((source / "audit.json").read_text())
    if manifest_digest(audit) != REFERENCE_AUDITS[task]:
        raise ValueError("Unexpected public validation source")
    rows = read_records(source / "public/validation.jsonl", audit["public_sha256"]["validation"])
    return rows, read_benchmark(source, task)["label_names"]


def transfer(task, source_rows, source_names, target_names):
    to_target = CORRESPONDENCES if task == "clinc150" else {v: k for k, v in CORRESPONDENCES.items()}
    mapped = [{"text": row["text"], "label": target_names.index(to_target[source_names[row["label"]]])}
              for row in source_rows if source_names[row["label"]] in to_target]
    if len(set(to_target.values())) != 4 or len({row["label"] for row in mapped}) != 4:
        raise ValueError("Expected four aligned intent pairs")
    return mapped


def probes(root, task, rows, names, publisher):
    other = "clinc150" if task == "banking77" else "banking77"
    examples, labels = validation(root, other)
    aligned = transfer(task, examples, labels, names)
    if len(aligned) != 4 * PER_LABEL[other]:
        raise ValueError("Unexpected transfer count")
    if task == "banking77":
        irrelevant = [r["text"] for r in examples if labels[r["label"]] in UNRELATED]
    else:
        if publisher is None:
            raise ValueError("Supply the publisher CLINC file for the out-of-scope check")
        raw = publisher.read_bytes()
        if hashlib.sha256(raw).hexdigest() != CLINC150_SOURCE_SHA256:
            raise ValueError("Invalid CLINC source")
        irrelevant = [text for text, label in json.loads(raw)["oos_val"] if label == "oos"]
    count = 200 if task == "banking77" else 100
    other_keys = {key(r["text"]) for r in aligned} | {key(t) for t in irrelevant}
    if (len(irrelevant) != count or len(other_keys) != len(aligned) + count
            or other_keys.intersection(key(r["text"]) for r in rows)):
        raise ValueError("Overlapping or incomplete public probe sets")
    # Dummy labels give the inputs a uniform tensor shape. They are never used for routing or scoring.
    return aligned, [{"text": text, "label": 0} for text in irrelevant]


def outcome(predicted, confidence, labels, cutoff):
    accepted = confidence >= cutoff
    right = predicted == labels
    return {"count": len(labels), "forced_correct": int(right.sum()), "accepted": int(accepted.sum()),
            "accepted_correct": int((accepted & right).sum()), "accepted_wrong": int((accepted & ~right).sum())}


def paired(clean, altered, truth):
    return {"flipped": int((clean != altered).sum()),
            "lost_correct": int(((clean == truth) & (altered != truth)).sum()),
            "gained_correct": int(((clean != truth) & (altered == truth)).sum())}


def batch_one(model, codec, device, rows, offline, cutoff, names):
    """Measure warm service including request parsing, encoding and the actual review rule."""
    spec = {"threshold": cutoff, "labels": names}
    requests = [json.dumps({"text": r["text"]}) for r in rows]
    reserved = codec.tokenizer.all_special_tokens
    elapsed = []
    prediction_diff = decision_diff = 0
    for i in list(range(6)) + list(range(len(requests))):
        torch.cuda.synchronize()
        started = perf_counter()
        text = parse_request(requests[i], reserved)
        data = codec.encode([{"text": text, "label": 0}])
        prediction, confidence = decide(model, codec, data, device)
        response = respond(int(prediction[0]), float(confidence[0]), spec)
        json.dumps(response)
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - started) * 1000)
        if len(elapsed) > 6:
            index, score = offline[i]
            prediction_diff += int(index != int(prediction[0]))
            decision_diff += int(response != respond(index, score, spec))
    times = sorted(elapsed[6:])
    return {"requests": len(times), "warmup": 6, "median_ms": times[math.ceil(.50 * len(times))-1],
            "p95_ms": times[math.ceil(.95 * len(times))-1], "prediction_differences": prediction_diff,
            "decision_differences": decision_diff}


def evaluate(evaluator, root, task, variant, run_id, digest, publisher, measure):
    rows, names = validation(root, task)
    mapped, irrelevant = probes(root, task, rows, names, publisher)
    calibration = threshold_split(rows, per_label=PER_LABEL[task])
    clean = [row for row, fit in zip(rows, calibration, strict=True) if not fit]
    noisy = [{**r, "text": transpose(r["text"])} for r in clean]

    def infer(data):
        return decide(evaluator.model, evaluator.codec, data, evaluator.device)

    main_pred, confidence = infer(evaluator.validation)
    prior = root / "beam" / f"{variant}-{run_id}-k{BEAMS}" / "verified.json"
    check = json.loads(prior.read_text())
    if (check["adapter_sha256"] != digest or check["validation"]["prediction_sha256"] !=
            manifest_digest(main_pred.tolist()) or check["variant"] != variant or check["run_id"] != run_id):
        raise ValueError("In-scope beam replay differs from the verified model")
    pred, conf = main_pred[~calibration], confidence[~calibration]
    labels = evaluator.validation.tensors[-1][~calibration]
    noisy_pred, noisy_conf = infer(evaluator.codec.encode(noisy))
    mapped_data = evaluator.codec.encode(mapped)
    mapped_pred, mapped_conf = infer(mapped_data)
    mapped_labels = mapped_data.tensors[-1]
    oos_pred, oos_conf = infer(evaluator.codec.encode(irrelevant))
    for scores in (confidence, noisy_conf, mapped_conf, oos_conf):
        if not scores.isfinite().all() or (scores <= 0).any() or (scores > 1).any():
            raise ValueError("Non-finite or out-of-range confidence")
    result = {"calibration": int(calibration.sum()), "cross_task_intents": {},
              "typo_changed": sum(x != y for x, y in zip(clean, noisy, strict=True)),
              "paired": paired(pred, noisy_pred, labels), "review": {}}
    for coverage in (60, 80, 90):
        cutoff = select_cutoff(confidence, calibration, coverage / 100)
        result["review"][str(coverage)] = {
            "threshold": cutoff, "clean": outcome(pred, conf, labels, cutoff),
            "typo": outcome(noisy_pred, noisy_conf, labels, cutoff),
            "transfer": outcome(mapped_pred, mapped_conf, mapped_labels, cutoff),
            "irrelevant": {"count": len(oos_pred), "accepted": int((oos_conf >= cutoff).sum())}}
    cutoff = result["review"]["80"]["threshold"]
    for label in mapped_labels.unique().tolist():
        subset = mapped_labels.eq(label)
        result["cross_task_intents"][names[label]] = outcome(
            mapped_pred[subset], mapped_conf[subset], mapped_labels[subset], cutoff)
    if measure:
        requests, offline = [], []
        for examples, predictions, scores, count in ((clean, pred, conf, 128), (irrelevant, oos_pred, oos_conf, 32)):
            for index in sorted(range(len(examples)), key=lambda i: key(examples[i]["text"]))[:count]:
                requests.append(examples[index])
                offline.append((int(predictions[index]), float(scores[index])))
        result["batch_one"] = batch_one(evaluator.model, evaluator.codec, evaluator.device,
                                        requests, offline, cutoff, names)
    return result


def load_reference(root, task, size, run_id):
    variant = f"{task}-{size}"
    model = MODEL_ID if size == "0.5B" else LARGE
    source = root / "data" / task / "reference"
    evaluator = Evaluation(source, task, model, root / "warm" / variant, torch.device("cuda", 0))
    digest = evaluator.public["adapter_sha256"]
    if run_id != "public":
        folder = root / "campaign" / run_id
        trial, plan = find_trial(root / "campaign", run_id)
        if trial["warm"] != variant or trial["kind"] != "reference" or trial["public_adapter_sha256"] != digest:
            raise ValueError("Unexpected training source")
        proof, _ = verify_evidence(folder, trial, plan, evaluator.audit)
        state = load_file(folder / "node-0/adapter/adapter_model.safetensors")
        digest = adapter_digest(state)
        if proof["adapter_sha256"] != digest:
            raise ValueError("Changed serving adapter")
        evaluator.install(state)
    return evaluator, variant, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), default="0.5B")
    parser.add_argument("--run-id", default="public")
    parser.add_argument("--clinc-source", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    devices = check_devices(1)
    task, root = args.task, args.root
    evaluator, variant, digest = load_reference(root, task, args.size, args.run_id)
    result = evaluate(evaluator, root, task, variant, args.run_id, digest, args.clinc_source, args.measure)
    report = {"variant": variant, "run_id": args.run_id, "gpu_uuids": devices, "adapter_sha256": digest, **result}
    output = root / "stress"
    output.mkdir(exist_ok=True)
    write_json(output / f"{variant}-{args.run_id}.json", report)
    print(json.dumps({"variant": variant, "run_id": args.run_id, **result["review"]["80"]}))


if __name__ == "__main__":
    main()

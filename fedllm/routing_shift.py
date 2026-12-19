"""Evaluation-only stress tests for short aligned English and Traditional Chinese requests."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from .causal import RoutingCodec, decode, predict
from .data import MODEL_ID, manifest_digest, read_records
from .idle_run import check_devices
from .one_time import adapter_digest
from .prepare import text_key
from .routing_data import write_json
from .routing_eval import Evaluation, score_predictions
from .routing_plan import LARGE, REFERENCE_AUDITS, find_trial
from .routing_robustness import SUPPORT_INTENTS, support_subset
from .routing_verify import verify_evidence

LANGUAGES = ("en", "zh-Hant")
INSTRUCTION_BILINGUAL = ("Classify the user's banking request, written in English or Chinese. "
                         "Reply only with the short intent name in English.")


def load_pairs(fixture, names, reference):
    with fixture.open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file, delimiter="\t"))
    counts = Counter(row["intent"] for row in cases)
    if (len(counts) != 12 or set(counts.values()) != {6} or not set(SUPPORT_INTENTS).issubset(counts)
            or not set(counts).issubset(names)):
        raise ValueError("Expected six paired examples per support intent and each of six other intents")
    keys = {text_key(row[language]) for row in cases for language in LANGUAGES}
    if "" in keys or len(keys) != 2 * len(cases):
        raise ValueError("Expected distinct, nonempty synthetic requests")
    # This audit is specific to the public benchmark simulation.
    for path in reference.glob("*/*.jsonl"):
        if any(text_key(row["text"]) in keys for row in read_records(path)):
            raise ValueError(f"Synthetic text collides with a benchmark example in {path.name}")
    return {language: [{"text": row[language], "label": names.index(row["intent"])} for row in cases]
            for language in LANGUAGES}


def paired_scores(labels, predictions, names):
    result = {}
    for language in LANGUAGES:
        values = predictions[language]
        result[language] = {"correct": int(values.eq(labels).sum()), "valid": int((values < len(names)).sum()),
                            "support": support_subset(labels, values, names)}
    left, right = (predictions[key].eq(labels) for key in LANGUAGES)
    return {**result, "pairs": len(labels), "only_english_correct": int((left & ~right).sum()),
            "only_chinese_correct": int((right & ~left).sum()), "both_correct": int((right & left).sum())}


@torch.no_grad()
def latency(model, codec, datasets, device):
    """Batch 1, pretokenized, same fixed decode cap, interleaved by language."""
    ids, mask = [torch.stack([ds.tensors[i] for ds in datasets.values()], dim=1).flatten(0, 1).to(device)
                 for i in (0, 1)]
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for i in list(range(6)) + list(range(len(ids))):
        torch.cuda.synchronize()
        started = perf_counter()
        decode(model, ids[i:i+1], mask[i:i+1], codec.answers.shape[1], codec.eos, codec.pad)
        torch.cuda.synchronize()
        elapsed.append(1000 * (perf_counter() - started))
    times = sorted(elapsed[6:])
    return {"requests": len(times), "batch": 1, "warmup": 6, "generated_positions": codec.answers.shape[1],
            "median_ms": times[math.ceil(len(times)*.5)-1], "p95_ms": times[math.ceil(len(times)*.95)-1],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    parser.add_argument("--run-id", default="public")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--zero-shot", action="store_true")
    args = parser.parse_args()
    devices = check_devices(1)
    root = args.root
    task = "banking77"
    source = root / "data" / task / "reference"
    variant = f"{task}-{args.size}"
    model_id = MODEL_ID if args.size == "0.5B" else LARGE
    evaluator = Evaluation(source, task, model_id, root / "warm" / variant, torch.device("cuda", 0))
    if manifest_digest(evaluator.audit) != REFERENCE_AUDITS[task]:
        raise ValueError("Reference data changed")
    start = evaluator.public["adapter_sha256"]
    if args.run_id != "public":
        trial, plan = find_trial(root / "campaign", args.run_id)
        folder = root / "campaign" / args.run_id
        if trial["warm"] != variant or trial["kind"] != "reference":
            raise ValueError("Mismatched task, distribution or model")
        proof, _ = verify_evidence(folder, trial, plan, evaluator.audit)
        receipt = json.loads((folder / "verified.json").read_text())
        state = load_file(folder / "node-0/adapter/adapter_model.safetensors")
        if proof["adapter_sha256"] != receipt["adapter_sha256"] or adapter_digest(state) != proof["adapter_sha256"]:
            raise ValueError("Unverified model")
        evaluator.install(state)
        start = proof["adapter_sha256"]
    names = evaluator.benchmark["label_names"]
    pairs = load_pairs(args.fixture, names, source)
    output = root / "language"
    output.mkdir(exist_ok=True)
    report = {"gpu_uuids": devices, "model": model_id, "adapter_sha256": start, "run_id": args.run_id,
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest()}
    if args.zero_shot:
        if args.run_id != "public":
            raise ValueError("Use the public entry point for zero-shot inference")
        with evaluator.model.disable_adapter():
            report["zero_shot_validation"] = {}
            for constrained in (False, True):
                vector = predict(evaluator.model, evaluator.codec, evaluator.validation, evaluator.device,
                                 constrained=constrained)
                report["zero_shot_validation"]["constrained" if constrained else "raw"] = score_predictions(
                    evaluator.validation.tensors[-1], vector, evaluator.audit, evaluator.audit)
    alternate = RoutingCodec(model_id, task, names, instruction=INSTRUCTION_BILINGUAL)
    for prompt, codec in (("original", evaluator.codec), ("bilingual", alternate)):
        datasets = {key: codec.encode(value) for key, value in pairs.items()}
        labels = datasets["en"].tensors[-1]
        if not torch.equal(labels, datasets["zh-Hant"].tensors[-1]):
            raise ValueError("Translation labels changed")
        if prompt == "original" and args.latency:
            report["latency"] = latency(evaluator.model, codec, datasets, evaluator.device)
        report[prompt] = {}
        for constrained in (False, True):
            predicted = {language: predict(evaluator.model, codec, dataset, evaluator.device, constrained=constrained)
                         for language, dataset in datasets.items()}
            report[prompt]["constrained" if constrained else "raw"] = paired_scores(labels, predicted, names)
    write_json(output / f"{args.run_id}-{args.size}.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

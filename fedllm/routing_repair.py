"""Exploratory public-only lexical repair ablation. This is never applied to service requests."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import manifest_digest, read_records
from .idle_run import check_devices
from .routing_data import TASKS, write_json
from .routing_robustness import threshold_split
from .routing_service import decide, select_cutoff
from .routing_stress import PER_LABEL, key, load_reference, outcome, paired, probes, transpose, validation

WORD = re.compile(r"""(?<!\S)[("'“‘]*([a-zA-Z]+)[,!?;:."'”’)]*(?=\s|$)""")


def omit(text):
    positions = [i for token in re.finditer(r"[A-Za-z]{4,}", text)
                 for i in range(token.start() + 1, token.end() - 1)]
    if not positions:
        return text
    index = positions[int.from_bytes(key(text)[8:16], "big") % len(positions)]
    return text[:index] + text[index+1:]


def lexicon(public_text):
    """Allow only unique repairs into repeated public words, never rewrite a known token."""
    counts = Counter(m.group(1).lower() for text in public_text for m in WORD.finditer(text))
    candidates = defaultdict(set)
    for word, count in counts.items():
        if count < 2 or len(word) < 4:
            continue
        for i in range(1, len(word) - 1):
            candidates[word[:i] + word[i+1:]].add(word)
            if i < len(word) - 2:
                candidates[word[:i] + word[i+1] + word[i] + word[i+2:]].add(word)
    return {wrong: next(iter(right)) for wrong, right in candidates.items()
            if len(right) == 1 and wrong not in counts}


def repair(text, lookup):
    edits = []
    for match in WORD.finditer(text):
        word = match.group(1)
        if not word.islower() or word not in lookup:
            continue
        edits.append((match.start(1), match.end(1), lookup[word]))
    if len(edits) != 1:
        return text
    start, end, candidate = edits[0]
    return text[:start] + candidate + text[end:]


def apply(rows, transform):
    return [{**row, "text": transform(row["text"])} for row in rows]


def run(args):
    devices = check_devices(1)
    task, root = args.task, args.root
    evaluator, variant, digest = load_reference(root, task, "0.5B", args.run_id)
    prior = json.loads((root / "stress" / f"{variant}-{args.run_id}.json").read_text())
    if prior["variant"] != variant or prior["run_id"] != args.run_id or prior["adapter_sha256"] != digest:
        raise ValueError("Use the same verified model for the robustness comparison")
    rows, names = validation(root, task)
    _, irrelevant = probes(root, task, rows, names, args.clinc_source)
    public = read_records(root / "data" / task / "reference/public/calibration.jsonl",
                          evaluator.audit["public_sha256"]["calibration"])
    lookup = lexicon(row["text"] for row in public)
    calibration = threshold_split(rows, per_label=PER_LABEL[task])
    clean = [r for r, fit in zip(rows, calibration, strict=True) if not fit]
    labels = evaluator.validation.tensors[-1][~calibration]
    baseline = prior["review"]["80"]

    def infer(dataset):
        return decide(evaluator.model, evaluator.codec, dataset, evaluator.device)

    predicted, scores = infer(evaluator.validation)
    beam = root / "beam" / f"{variant}-{args.run_id}-k4" / "verified.json"
    if (json.loads(beam.read_text())["validation"]["prediction_sha256"] != manifest_digest(predicted.tolist())
            or select_cutoff(scores, calibration) != baseline["threshold"]):
        raise ValueError("Clean reference or cutoff changed")
    cutoff = baseline["threshold"]

    def fixed(requests):
        return apply(requests, lambda t: repair(t, lookup))

    result = {"run_id": args.run_id, "variant": variant, "adapter_sha256": digest, "gpu_uuids": devices,
              "public_lexicon_sha256": manifest_digest(lookup), "threshold": cutoff}
    for condition, inputs in (("clean", clean), ("typo", apply(clean, transpose)), ("deletion", apply(clean, omit))):
        restored = fixed(inputs)
        pred, conf = ((predicted[~calibration], scores[~calibration]) if condition == "clean"
                      else infer(evaluator.codec.encode(inputs)))
        # Retain the exact batch layout for the clean comparison.
        if condition == "clean":
            changed_pred, changed_conf = infer(evaluator.codec.encode(fixed(rows)))
            corrected, adjusted = changed_pred[~calibration], changed_conf[~calibration]
        else:
            corrected, adjusted = infer(evaluator.codec.encode(restored))
        before = outcome(pred, conf, labels, cutoff)
        if condition in baseline and before != baseline[condition]:
            raise ValueError("Original public stress results failed to replay")
        result[condition] = {"before": before, "after": outcome(corrected, adjusted, labels, cutoff),
                             "paired": paired(pred, corrected, labels),
                             "corrupted": sum(a != b for a, b in zip(clean, inputs, strict=True)),
                             "edited": sum(a != b for a, b in zip(inputs, restored, strict=True)),
                             "exactly_restored": sum(a != b and b == c for a, b, c in
                                                     zip(inputs, clean, restored, strict=True))}
    _, original = infer(evaluator.codec.encode(irrelevant))
    _, adjusted = infer(evaluator.codec.encode(fixed(irrelevant)))
    accepted = int((original >= cutoff).sum())
    if accepted != baseline["irrelevant"]["accepted"]:
        raise ValueError("Irrelevant requests failed to replay")
    result["irrelevant"] = {"count": len(irrelevant), "before": accepted, "after": int((adjusted >= cutoff).sum())}
    out = root / "repair"
    out.mkdir(exist_ok=True)
    write_json(out / f"{variant}-{args.run_id}.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--run-id", default="public")
    parser.add_argument("--clinc-source", type=Path)
    args = parser.parse_args()
    if args.run_id not in ("public", *(f"{args.task}-sft-{seed}" for seed in (42, 43, 44))):
        parser.error("This ablation uses the public and three SFT references")
    run(args)


if __name__ == "__main__":
    main()

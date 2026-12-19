"""Compare offline review rules on single public requests with frozen SFT adapters."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .causal import IntentTrie
from .data import manifest_digest
from .idle_run import check_devices
from .routing_beam import beam_decode
from .routing_data import TASKS, write_json
from .routing_robustness import SUPPORT_INTENTS, threshold_split
from .routing_service import BEAMS, decisions, request_input
from .routing_stress import PER_LABEL, load_reference, probes, validation

COVERAGES = (20, 40, 60, 80, 90)


def counts(correct, accepted):
    if correct.shape != accepted.shape or correct.dtype != torch.bool or accepted.dtype != torch.bool:
        raise ValueError("Expected matched boolean masks")
    return {"count": len(correct), "accepted": int(accepted.sum()), "correct": int((accepted & correct).sum()),
            "wrong": int((accepted & ~correct).sum())}


def review_curve(values, calibration, correct, unrelated):
    """Only in-scope calibration scores determine thresholds. Allow ties at each cutoff."""
    if (values.ndim != 1 or values.shape != calibration.shape or values.shape != correct.shape
            or calibration.dtype != torch.bool or correct.dtype != torch.bool
            or not calibration.any() or calibration.all() or not values.isfinite().all()
            or unrelated.ndim != 1 or not len(unrelated) or not unrelated.isfinite().all()):
        raise ValueError("Invalid review evaluation")
    fit, held = values[calibration], values[~calibration]
    outcomes = correct[~calibration]
    ranking = held.argsort(descending=True, stable=True)
    result = {}
    for target in COVERAGES:
        threshold = float(fit.topk(math.ceil(target * len(fit) / 100)).values[-1])
        selected = held >= threshold
        fixed = torch.zeros_like(selected)
        fixed[ranking[:math.ceil(target * len(held) / 100)]] = True
        result[str(target)] = {"threshold": threshold, "calibration_accepted": int((fit >= threshold).sum()),
                               "online": counts(outcomes, selected), "fixed_count": counts(outcomes, fixed),
                               "unrelated": len(unrelated), "unrelated_accepted": int((unrelated >= threshold).sum())}
    return result


def guardrails(names, truth, first, second, accepted):
    """Count routing to ordinary intents among security-related support examples."""
    if (truth.ndim != 1 or not len(truth) or accepted.dtype != torch.bool or accepted.shape != truth.shape
            or first.shape != truth.shape or second.shape != truth.shape or first.eq(second).any()
            or any((x < 0).any() or (x >= len(names)).any() for x in (truth, first, second))):
        raise ValueError("Missing or invalid paired examples")
    ids = torch.tensor([names.index(label) for label in SUPPORT_INTENTS])
    important = torch.isin(truth, ids)
    top = torch.isin(first, ids)
    alternative = torch.isin(second, ids)
    result = {}
    for name, extra_review in (("original", torch.zeros_like(top)), ("first", top), ("either", top | alternative)):
        kept = accepted & ~extra_review
        result[name] = {
            "support": int(important.sum()), "ordinary": int((~important).sum()),
            "support_reviewed": int((important & ~kept).sum()),
            "support_routed_correctly": int((important & kept & first.eq(truth)).sum()),
            "support_to_ordinary": int((important & kept & ~top).sum()),
            "ordinary_reviewed": int((~important & ~kept).sum()),
            "overall": counts(first.eq(truth), kept),
        }
    return result


@torch.no_grad()
def ordered_predictions(evaluator, rows):
    codec, device = evaluator.codec, evaluator.device
    answers = codec.answers.to(device)
    lengths = answers.ne(codec.pad).sum(1)
    trie = IntentTrie(codec.answers, codec.eos, codec.pad, device)
    results, timings = [], []
    # Pre-serialize each line. Include request parsing, encoding and scoring in the recorded time.
    requests = [json.dumps({"text": row["text"]}) for row in rows]
    torch.cuda.reset_peak_memory_stats()
    for i, line in enumerate(requests[:6] + requests):
        started = perf_counter()
        ids, mask, _, _ = request_input(codec, line).tensors
        first, score, second, other = beam_decode(evaluator.model, ids.to(device), mask.to(device), answers,
                                                  trie, codec.eos, codec.pad, beams=BEAMS, runner_up=True)
        probability = (score / lengths[first]).exp()
        item = (int(first.item()), int(second.item()), float(probability.item()), float(score.item()),
                float((score - other).item()))
        if i >= 6:
            results.append(item)
            timings.append(perf_counter() - started)
            if len(results) % 500 == 0:
                print(f"Scored {len(results)} requests", flush=True)
    first, second, geometric, joint, margin = [torch.tensor(v) for v in zip(*results, strict=True)]
    times = sorted(timings)
    resources = {"requests": len(results), "peak_bytes": torch.cuda.max_memory_allocated(),
                 **{f"p{q}_ms": 1000 * times[math.ceil(q * len(times) / 100) - 1] for q in (50, 95)}}
    return first, second, {"geometric": geometric, "joint": joint, "margin": margin}, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--clinc-source", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    args = parser.parse_args()
    gpu = check_devices(1)
    task, root, size = args.task, args.root, args.size
    arm = "sft" if size == "0.5B" else "scale-sft"
    run = f"{task}-{arm}-42"
    evaluator, variant, digest = load_reference(root, task, size, run)
    verification = json.loads((root / "campaign" / run / "verified.json").read_text())
    if verification["adapter_sha256"] != digest or verification["status"] != "verified":
        raise ValueError("Serving weights do not match the release")
    rows, names = validation(root, task)
    _, unrelated = probes(root, task, rows, names, args.clinc_source)
    fit = threshold_split(rows, per_label=PER_LABEL[task])
    first, second, scores, resources = ordered_predictions(evaluator, rows + unrelated)
    n = len(rows)
    truth = evaluator.validation.tensors[-1]
    correct = first[:n] == truth
    result = {"task": task, "variant": variant, "run_id": run, "gpu_uuids": gpu, "adapter_sha256": digest,
              "calibration": int(fit.sum()), "forced_correct": int(correct[~fit].sum()), "resources": resources,
              "request_batch": 1, "review": {}}
    for key, values in scores.items():
        result["review"][key] = review_curve(values[:n], fit, correct, values[n:])
    reference = result["review"]["geometric"]["80"]
    cutoff = reference["threshold"]
    actions = decisions(first[:n], scores["geometric"][:n], names, cutoff)
    result["validation_decisions_sha256"] = manifest_digest(actions)
    if size == "0.5B":
        handoff = root / "single-request" / run
        previous = json.loads((handoff / "evidence.json").read_text())
        checked = json.loads((handoff / "replayed.json").read_text())
        if (checked["status"] != "verified" or previous["manifest_sha256"] != checked["manifest_sha256"]
                or result["validation_decisions_sha256"] != previous["validation_decisions_sha256"]
                or cutoff != previous["threshold"] or checked["false_accepted"] != reference["unrelated_accepted"]
                or checked["accepted_correct"] != reference["online"]["correct"]
                or checked["accepted"] != reference["online"]["accepted"]):
            raise ValueError("Original decision rule failed to reproduce the single-request service")
        result["verified_manifest_sha256"] = checked["manifest_sha256"]
    if task == "banking77":
        selected = scores["geometric"][:n][~fit] >= cutoff
        result["support_review"] = guardrails(names, truth[~fit], first[:n][~fit], second[:n][~fit], selected)
    output = root / "review"
    output.mkdir(exist_ok=True)
    if (output / f"{variant}.json").exists():
        raise FileExistsError("A review report for this model already exists")
    write_json(output / f"{variant}.json", result)
    print(json.dumps({"variant": variant, "reference": reference, "timing": resources}))


if __name__ == "__main__":
    main()

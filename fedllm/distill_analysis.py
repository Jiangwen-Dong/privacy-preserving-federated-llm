"""Check public-prompt distillation and resample paired releases and validation examples."""

import argparse
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .data import manifest_digest
from .distill import ENTRY, ReplyRound, consensus
from .one_time import adapter_digest
from .routing_analysis import resampled_scores, stratified_indices
from .routing_data import TASKS, write_json
from .routing_distill import MODES, RECIPE, inputs, read
from .routing_eval import score_predictions
from .routing_robustness import threshold_split
from .routing_stress import PER_LABEL

SITES = ("start", "gold", "down", "public", "both")
SHARED = ("start", "down", "public", "both")
REPEATS = (42, 43, 44)
FIELDS = ("macro_f1", "accuracy", "validity", "weakest")
PAIRS = (("both", "down"), ("both", "public"), ("both", "gold"), ("down", "gold"),
         ("gold", "start"), ("both", "start"), ("down", "start"), ("public", "down"))


def site_measures(scores):
    """Average pooled performance of the site models. Minimize their own-site estimates."""
    if scores.ndim != 4 or scores.shape[-1] != len(FIELDS) or scores.shape[2] not in (1, 3):
        raise ValueError("Expected draw by release by site by metric")
    measures = scores.mean(axis=2)
    measures[:, :, -1] = scores[:, :, :, -1].min(axis=2)
    return measures


def sample_measures(labels, predictions, counts, draws, *, seed=20261220):
    """Share both release and within-intent draws across models and participants."""
    if not predictions or draws < 1:
        raise ValueError("No predictions or missing resamples")
    rng = np.random.default_rng(seed)
    reps = len(REPEATS)
    output = {key: np.empty((draws + 1, len(FIELDS))) for key in predictions}
    # Row zero is the original evaluation. The remaining rows use new samples.
    for start in range(0, draws + 1, 48):
        size = min(draws + 1 - start, 48)
        rows = stratified_indices(labels, counts.shape[1], rng, size)
        ids = rng.integers(reps, size=(size, reps))
        if start == 0:
            rows[0] = np.arange(len(labels))
            ids[0] = np.arange(reps)
        for key, group in predictions.items():
            clients = group.shape[1]
            if group.shape != (reps, clients, len(labels)) or clients not in (1, len(counts)):
                raise ValueError("Mismatched release, site or validation count")
            scores = np.empty((size, reps, clients, len(FIELDS)))
            for r in range(reps):
                for i in range(clients):
                    weights = counts if clients == 1 else counts[i:i+1]
                    scores[:, r, i] = resampled_scores(labels, group[r, i], rows, weights)
            totals = site_measures(scores)
            output[key][start:start+size] = totals[np.arange(size)[:, None], ids].mean(axis=1)
    return output


def compare(values):
    means = {k: dict(zip(FIELDS, v[0].tolist(), strict=True)) for k, v in values.items()}
    differences = {}
    for first, second in PAIRS:
        if first not in values or second not in values:
            continue
        diff = (values[first] - values[second]) * 100
        bounds = np.quantile(diff[1:], [.025, .975], axis=0)
        differences[f"{first} minus {second}"] = {
            key: dict(points=float(diff[0, i]), lower=float(bounds[0, i]), upper=float(bounds[1, i]))
            for i, key in enumerate(FIELDS)}
    return {"means": means, "contrasts": differences}


def check_packets(folder, report, prompts, names):
    stages = ["up-public", "up-both", "down-public", "down-both", "down-down"]
    if set(report["messages"]) != set(stages):
        raise ValueError("Missing comparison stage")
    replies = {}
    for stage in stages:
        record = report["messages"][stage]
        senders, receivers = (3, 1) if stage.startswith("up-") else (1, 3)
        spec = ReplyRound.for_public(prompts, names, report["run_id"], stage, senders)
        packets = [(i, (folder / f"{stage}-{i}.bin").read_bytes()) for i in range(senders)]
        expected = {i: sha256(b).hexdigest() for i, b in packets}
        if (record["context"] != spec.context or record["senders"] != senders or record["receivers"] != receivers
                or record["sha256"] != {str(k): v for k, v in expected.items()}
                or record["packet_bytes"] != sum(len(b) for _, b in packets) * receivers
                or record["content_bytes"] != ENTRY.size * len(prompts) * senders * receivers):
            raise ValueError("Packet receipt changed")
        batch = spec.receive(packets, expected)
        if stage == "up-public" and any(not torch.equal(x.labels, batch[0].labels)
                                        or not torch.equal(x.first_weight, batch[0].first_weight) for x in batch):
            raise ValueError("The public substitution must use three identical teachers")
        answers, dropped = consensus(batch, len(names))
        if (record["mean_mass_removed"] != float(dropped.mean())
                or record["max_mass_removed"] != float(dropped.max())):
            raise ValueError("Unexpected two-intent aggregation")
        replies[stage] = answers
    return {f"{side}_changed_first": int((replies[side + "-both"].labels[:, 0] !=
                                         replies[side + "-public"].labels[:, 0]).sum())
            for side in ("up", "down")}


def check_run(root, folder, task, repeat):
    report = read(folder / "complete.json")
    trial, digest, names, prompts, rows, meta = inputs(root, task, repeat)
    run_id = trial["run_id"]
    if (report["run_id"] != run_id or report["task"] != task or report["repeat"] != repeat
            or report["status"] != "complete" or not report["public_fit_only"]
            or report["anchors"] != meta or report["recipe"] != RECIPE or report["campaign_sha256"] != digest):
        raise ValueError("Inconsistent public fitting source")
    packets = check_packets(folder, report, prompts, names)
    audit = read(root / "data" / task / "reference" / "audit.json")
    labels = torch.tensor([r["label"] for r in rows])
    held = labels[~threshold_split(rows, per_label=PER_LABEL[task])]
    peer_scores = read(root / "robustness" / f"{run_id}.json")["results"]["local"]
    pub = read(root / "baseline" / f"{task}-1.5B" / "verified.json")
    vectors = {mode: {} for mode in MODES}
    for i in range(4):
        common = i == 3
        owner = "shared" if common else f"site{i}"
        initial = load_file(root / ("warm/" + task + "-1.5B/adapter.safetensors" if common else
                                    f"campaign/{run_id}/node-{i}/local.safetensors"))
        original = adapter_digest(initial)
        if common and pub["public_adapter_sha256"] != original:
            raise ValueError("Unknown public teacher")
        for arm in (SHARED if common else SITES):
            key = f"{owner}-{arm}"
            entry = report["models"][key]
            if (entry["initial"] != original or entry["steps"] != (
                    0 if arm == "start" else math.ceil(len(prompts) / RECIPE["batch"]))):
                raise ValueError("Different public starting point or step count")
            if arm == "start":
                baseline = pub["scores"]["raw"] if common else peer_scores[i]
                if entry["adapter_sha256"] != original or entry["scores"]["raw"] != baseline:
                    raise ValueError("Baseline did not replay")
            else:
                state = load_file(folder / f"{key}.safetensors")
                if (state.keys() != initial.keys() or adapter_digest(state) != entry["adapter_sha256"]
                        or entry["adapter_sha256"] == original or entry["training"]["seconds"] <= 0
                        or any(p.shape != initial[k].shape or p.dtype != initial[k].dtype or not p.isfinite().all()
                               or (".lora_A." in k and not torch.equal(initial[k], p)) for k, p in state.items())):
                    raise ValueError("Unexpected public adapter")
            for mode, collection in vectors.items():
                truth = labels if mode in ("raw", "beam4") else held
                pred = read(folder / f"{key}-{mode}.json")
                if any(type(x) is not int for x in pred):
                    raise ValueError("Non-integer intent")
                score = score_predictions(truth, torch.tensor(pred), audit, audit)
                if score != entry["scores"][mode] or (mode != "raw" and score["validity"] != 1):
                    raise ValueError("Incorrect public model scores")
                collection[key] = pred
    if len(report["models"]) != 19:
        raise ValueError("Expected 15 site models and four shared models")
    diagnostic = {**packets, "report_sha256": manifest_digest(report), "run_id": run_id,
                  "revision": report["revision"], "gpu_uuids": report["gpu_uuids"]}
    return vectors, diagnostic, labels.numpy(), held.numpy(), np.asarray(audit["label_counts"]), digest, meta


def evaluate(root, results, draws):
    summary = {"tasks": {}, "draws": draws}
    for task in TASKS:
        vectors, metadata = [], []
        for repeat in REPEATS:
            path = results / f"{task}-once-{repeat}"
            cases, diagnostic, clean, held, counts, digest, anchors = check_run(root, path, task, repeat)
            if summary.setdefault("campaign_sha256", digest) != digest:
                raise ValueError("Mixed campaigns")
            vectors.append(cases)
            metadata.append(diagnostic)
        result = {"runs": metadata, "anchors": anchors}
        for mode in MODES:
            print("Resampling", task, mode, flush=True)
            labels = clean if mode in ("raw", "beam4") else held
            result[mode] = {}
            for title, methods, members in (("sites", SITES, ["site0", "site1", "site2"]),
                                             ("shared", SHARED, ["shared"])):
                predicted = {k: np.asarray([[v[mode][f"{m}-{k}"] for m in members] for v in vectors])
                             for k in methods}
                result[mode][title] = compare(sample_measures(labels, predicted, counts, draws))
        summary["tasks"][task] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report file")
    write_json(args.output, evaluate(args.root, args.results, args.draws))


if __name__ == "__main__":
    main()

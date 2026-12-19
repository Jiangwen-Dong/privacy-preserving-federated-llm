"""Verify the whole routing study and estimate paired differences on shared validation records."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import manifest_digest, read_benchmark, read_records
from .partition_audit import audit_partition
from .routing_data import KINDS, TASKS, pool_digest, write_json
from .routing_eval import score_predictions
from .routing_plan import REFERENCE_AUDITS, build_plan, composition, open_plan, schedule, settings
from .routing_robustness import support_subset
from .routing_verify import verify_evidence

METRICS = ("macro_f1", "accuracy", "validity", "reference_worst")
MODES = ("raw", "constrained")
CONTRASTS = (
    ("sft", "public"), ("rloo", "public"), ("hybrid", "public"), ("once", "public"),
    ("rloo", "sft"), ("hybrid", "sft"), ("sft", "once"), ("columns", "sft"),
    ("columns", "low-lr"), ("low-lr", "sft"), ("blocks", "stratified"),
    ("blocks", "sft"), ("stratified", "sft"),
)


def stratified_indices(labels, classes, rng, draws):
    """Draw one shared set of examples per replicate. Preserve validation class supports."""
    by_class = [np.flatnonzero(labels == label) for label in range(classes)]
    if any(len(group) == 0 for group in by_class):
        raise ValueError("All classes must have validation examples")
    return np.concatenate([rng.choice(group, (draws, len(group))) for group in by_class], axis=1)


def resampled_scores(labels, prediction, indices, site_counts):
    """Compute macro-F1 including invalid answers as misses, with fixed reference site weights."""
    draws = len(indices)
    classes = site_counts.shape[1]
    support = np.bincount(labels, minlength=classes)
    guesses, targets = prediction[indices], labels[indices]
    valid = guesses < classes
    correct = guesses == targets
    offsets = (classes + 1) * np.arange(draws)[:, None]
    bins = (guesses + offsets).ravel()

    def summed(weights=None):
        flat = np.bincount(bins, weights=weights, minlength=(classes+1) * draws)
        return flat.reshape(draws, classes+1)[:, :classes]

    true_positives = summed(correct.ravel())
    f1 = (2 * true_positives / (support + summed())).mean(1)
    sites = []
    for hist in site_counts:
        present = hist > 0
        weight = hist / support
        totals = summed(weight[targets].ravel())
        sites.append((2 * true_positives[:, present] * weight[present]
                      / (hist[present] + totals[:, present])).mean(1))
    return np.column_stack((f1, correct.mean(1), valid.mean(1), np.min(sites, axis=0)))


def bootstrap(labels, vectors, site_counts, *, draws=4000, seed=20261220, independent_repeats=False):
    """Pointwise percentile intervals conditional on a partition and public adapter.

    Sample the same repeat IDs and validation rows across methods. Resample within
    each class once per draw, shared across all model repetitions and all methods.
    For sensitivity, resample repeats independently between training arms while
    keeping all decoders of a given checkpoint paired.
    """
    if not vectors or draws < 1:
        raise ValueError("Expected predictions and positive draws")
    repeats = max(map(len, vectors.values()))
    if any(len(v) not in (1, repeats) for v in vectors.values()):
        raise ValueError("Inconsistent repeat count")
    if any(np.asarray(v).shape != (len(v), len(labels)) for v in vectors.values()):
        raise ValueError("Validation example counts disagree")
    rng = np.random.default_rng(seed)
    repeat_rng = np.random.default_rng(seed + 1)
    result = {key: np.empty((draws, len(METRICS))) for key in vectors}
    for start in range(0, draws, 64):
        count = min(64, draws - start)
        resampled = stratified_indices(labels, site_counts.shape[1], rng, count)
        positions = rng.integers(repeats, size=(count, repeats))
        choices = {}
        for key, group in vectors.items():
            if independent_repeats:
                arm = key.split("/", 1)[0]
                if arm not in choices:
                    choices[arm] = repeat_rng.integers(repeats, size=(count, repeats))
                positions = choices[arm]
            scores = np.stack([resampled_scores(labels, vector, resampled, site_counts) for vector in group], axis=1)
            result[key][start:start+count] = (scores[:, 0] if len(group) == 1 else
                                              scores[np.arange(count)[:, None], positions].mean(axis=1))
    return result


def intervals(labels, vectors, site_counts, means, draws, *, independent_repeats=False):
    estimates = bootstrap(labels, vectors, site_counts, draws=draws, independent_repeats=independent_repeats)
    comparisons = {}
    pairs = [(f"{a}/{mode}", f"{b}/{mode}") for a, b in CONTRASTS for mode in ("raw", "beam4")]
    pairs += [(f"{arm}/{a}", f"{arm}/{b}") for arm in ("public", "sft", "rloo", "hybrid", "once", "columns")
              for a, b in (("constrained", "raw"), ("beam4", "raw"), ("beam4", "constrained"))]
    for first, second in pairs:
        if first not in estimates or second not in estimates:
            continue
        differences = (estimates[first] - estimates[second]) * 100
        low, high = np.quantile(differences, [.025, .975], axis=0)
        comparisons[f"{first} minus {second}"] = {
            name: {"points": (means[first][name] - means[second][name]) * 100,
                   "lower": float(low[i]), "upper": float(high[i])} for i, name in enumerate(METRICS)}
    return comparisons


def timings(directory, trial):
    """Summarize the slowest rank in each round without adding durations across sites."""
    nodes = len(trial["sizes"])
    exit_status = json.loads((directory / "training-exit.json").read_text())
    if exit_status["exit_code"] != 0 or not 0 < exit_status["seconds_including_queue"] < math.inf:
        raise ValueError("Missing successful training exit or elapsed time")
    rounds = [json.loads((directory / f"node-{node}/metrics.json").read_text())["rounds"] for node in range(nodes)]
    if any(len(records) != trial["rounds"] for records in rounds):
        raise ValueError("Missing round")
    for records in rounds:
        for row in records:
            if (not 0 < row["train_s"] < math.inf or not 0 <= row["aggregation_s"] < math.inf
                    or not math.isclose(row["round_s"], row["train_s"] + row["aggregation_s"], abs_tol=1e-6)):
                raise ValueError("Inconsistent round durations")
    maxima = [max(row["round_s"] for row in group) for group in zip(*rounds, strict=True)]
    return {"max_rank_round_s": maxima, "training_launch_s_including_queue": exit_status["seconds_including_queue"]}


def checked_sources(root, task):
    directory = root / "data" / task
    reference = directory / "reference"
    audits = {}
    pool = None
    for kind in KINDS:
        folder = directory / kind
        audit = audit_partition(folder, reference)
        if kind == "reference" and manifest_digest(audit) != REFERENCE_AUDITS[task]:
            raise ValueError("Unexpected reference partition")
        if audit != json.loads((folder / "audit.json").read_text()):
            raise ValueError("Audit no longer matches data")
        shards = [read_records(folder / f"node-{i}/train.jsonl", value) for i, value in enumerate(audit["shard_sha256"])]
        identity = pool_digest(shards)
        if pool is not None and pool != identity:
            raise ValueError("Training pool differs between assignments")
        pool = identity
        audits[kind] = audit
    for kind in ("blocks", "stratified"):
        if audits[kind]["shard_sizes"] != audits["reference"]["shard_sizes"]:
            raise ValueError("The label redistribution changed site volumes")
    return audits, pool


def collect(root, plan, task, partial, beam=False):
    source = root / "data" / task / "reference"
    audits, identity = checked_sources(root, task)
    reference = audits["reference"]
    rows = read_records(source / "public/validation.jsonl", reference["public_sha256"]["validation"])
    labels = torch.tensor([row["label"] for row in rows])
    names = read_benchmark(source, task)["label_names"]
    entries = []
    vectors = defaultdict(list)
    digest = manifest_digest(plan)

    def score(directory, arm, report, kind, metadata, variant):
        sources = {mode: (directory / f"{mode}.json", report["scores"][mode]) for mode in MODES}
        if beam:
            name = metadata["run_id"] if metadata["repeat"] is not None else "public"
            folder = root / "beam" / f"{variant}-{name}-k4"
            if not partial or (folder / "verified.json").is_file():
                secondary = json.loads((folder / "verified.json").read_text())
                identity = report.get("adapter_sha256", report.get("public_adapter_sha256"))
                if (secondary["variant"] != variant or secondary["task"] != task or secondary["beams"] != 4
                        or secondary["adapter_sha256"] != identity or secondary["run_id"] != name):
                    raise ValueError("Beam evaluation is not paired with the original checkpoint")
                sources["beam4"] = (folder / "predictions.json", secondary["validation"])
        for mode, (path, expected) in sources.items():
            values = json.loads(path.read_text())
            if any(type(x) is not int for x in values):
                raise ValueError("Non-integer predictions")
            prediction = torch.tensor(values)
            scored = score_predictions(labels, prediction, reference, audits[kind])
            if scored != expected:
                raise ValueError(f"Prediction verification failed at {directory}")
            if mode != "raw" and scored["validity"] != 1.:
                raise ValueError("Invalid constrained answer")
            summary = {**metadata, "task": task, "arm": arm, "decoder": mode,
                       **{key: scored[key] for key in (*METRICS, "native_worst", "examples",
                                                       "reference_sites", "native_sites")}}
            if task == "banking77":
                summary["support_subset"] = support_subset(labels, prediction, names)
            entries.append(summary)
            vectors[f"{arm}/{mode}"].append(prediction.numpy())

    for size, arm in (("0.5B", "public"), ("1.5B", "public-large")):
        variant = f"{task}-{size}"
        baseline = root / "baseline" / variant
        receipt = json.loads((baseline / "verified.json").read_text())
        calibration = json.loads((root / "warm" / variant / "calibration.json").read_text())
        if (receipt["public_adapter_sha256"] != calibration["adapter_sha256"]
                or receipt["scores"]["raw"]["prediction_sha256"] != calibration["prediction_sha256"]):
            raise ValueError("Public baseline replay differs from calibration")
        score(baseline, arm, receipt, "reference", {"run_id": variant, "repeat": None}, variant)
    for trial in plan["trials"]:
        if trial["task"] != task:
            continue
        directory = root / "campaign" / trial["run_id"]
        if partial and not (directory / "verified.json").exists():
            continue
        receipt = json.loads((directory / "verified.json").read_text())
        audit = audits[trial["kind"]]
        benchmark = read_benchmark(root / "data" / task / trial["kind"], task)
        if (receipt["trial"] != trial or receipt["campaign_sha256"] != digest or receipt["status"] != "verified"
                or manifest_digest(audit) != trial["partition_audit_sha256"]
                or manifest_digest(benchmark) != trial["benchmark_sha256"]
                or trial["sizes"] != audit["shard_sizes"]
                or any(trial[k] != v for k, v in settings(trial["arm"]).items())):
            raise ValueError(f"Unexpected run identity at {directory}")
        public = json.loads((root / "baseline" / trial["warm"] / "verified.json").read_text())
        if trial["public_adapter_sha256"] != public["public_adapter_sha256"]:
            raise ValueError("Unmatched initialization")
        proof, live = verify_evidence(directory, trial, digest, audit)
        if (json.loads(json.dumps(proof)) != {k: receipt[k] for k in proof}
                or live["prediction_sha256"] != receipt["scores"]["raw"]["prediction_sha256"]):
            raise ValueError(f"Evidence changed since replay at {directory}")
        metadata = {"run_id": trial["run_id"], "repeat": trial["seed"], "sites": len(trial["sizes"]),
                    "distribution": trial["kind"], "rollout_prompts": trial.get("rollout_prompts", 0),
                    **timings(directory, trial),
                    "epsilon": proof["privacy"]["epsilon"], "per_site_epsilon": proof["privacy"]["per_node_epsilon"],
                    "journal_reservations": sum(x["reservations"] for x in proof["journals"]),
                    "site_steps": sum(x["charged_steps"] for x in proof["journals"]),
                    **{k: proof[k] for k in ("coordinates", "sent_payload_bytes", "busiest_site_bytes", "train_s",
                                               "peak_train_vram_bytes", "revision", "adapter_sha256", "gpu_uuids")}}
        score(directory, trial["arm"], receipt, trial["kind"], metadata, trial["warm"])
    return labels.numpy(), np.asarray(reference["label_counts"]), vectors, entries, identity


def summarize(entries):
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry["arm"] + "/" + entry["decoder"]].append(entry)
    result = {}
    for key, group in grouped.items():
        fields = [*METRICS, "native_worst", "epsilon", "train_s", "sent_payload_bytes",
                  "peak_train_vram_bytes", "busiest_site_bytes"]
        values = {field: float(np.mean([r[field] for r in group])) for field in fields if field in group[0]}
        values["repeats"] = len(group)
        values["macro_f1_sd"] = float(np.std([r["macro_f1"] for r in group], ddof=1)) if len(group) > 1 else None
        if "max_rank_round_s" in group[0]:
            times = [t for r in group for t in r["max_rank_round_s"]]
            values.update(median_round_s=float(np.median(times)), p95_round_s=float(np.quantile(times, .95)),
                          observed_rounds=len(times),
                          mean_training_launch_s_including_queue=float(np.mean(
                              [r["training_launch_s_including_queue"] for r in group])))
        if "support_subset" in group[0]:
            values["support_subset"] = {k: float(np.mean([r["support_subset"][k] for r in group]))
                                        for k in group[0]["support_subset"]}
        result[key] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Report only completed development runs")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--with-beam", action="store_true", help="Verify the inference-only width-four comparison")
    args = parser.parse_args()
    plan = open_plan(args.root / "campaign")
    width = max(t.get("rollout_prompts", 0) for t in plan["trials"])
    if plan != build_plan(args.root / "data", args.root / "warm", rollout_prompts=width):
        raise ValueError("Input identity or calibrated schedule differs from the precommitted plan")
    bound = composition(plan["trials"])
    if (not math.isclose(bound, plan["planned_epsilon"], rel_tol=1e-10)
            or [(t["task"], t["arm"], t["seed"]) for t in plan["trials"]] != list(schedule())):
        raise ValueError("Campaign does not match the registered schedule")
    result = {"campaign_sha256": manifest_digest(plan), "planned_epsilon": bound, "delta": plan["delta"],
              "draws": args.draws, "partial": args.partial, "with_beam": args.with_beam, "tasks": {}}
    runs = []
    for task in TASKS:
        labels, weights, vectors, entries, identity = collect(args.root, plan, task, args.partial, args.with_beam)
        means = summarize(entries)
        print(f"Checked {task} with {sum(e['decoder'] == 'raw' for e in entries)-2} completed training runs", flush=True)
        eligible = {k: v for k, v in vectors.items() if k.startswith("public/") or len(v) == 3}
        contrasts = intervals(labels, eligible, weights, means, args.draws)
        sensitivity = intervals(labels, eligible, weights, means, args.draws, independent_repeats=True)
        result["tasks"][task] = {"pool_sha256": identity, "means": means, "contrasts": contrasts,
                                 "independent_repeat_sensitivity": sensitivity}
        runs.extend(entries)
    private = [r for r in runs if r["repeat"] is not None and r["decoder"] == "raw"]
    completed = {r["run_id"] for r in private}
    charged = [t for t in plan["trials"] if t["run_id"] in completed]
    result.update(completed=len(completed), completed_epsilon=composition(charged),
                  site_journals=sum(r["sites"] for r in private),
                  reservations=sum(r["journal_reservations"] for r in private),
                  site_steps=sum(r["site_steps"] for r in private),
                  total_sent_bytes=sum(r["sent_payload_bytes"] for r in private))
    if not args.partial and (len(completed) != len(plan["trials"]) or result["completed_epsilon"] != bound):
        raise ValueError("Incomplete study")
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "summary.json", result)
    write_json(args.output / "runs.json", runs)
    with (args.output / "metrics.csv").open("x", newline="") as target:
        keys = ("run_id", "task", "arm", "repeat", "decoder", *METRICS, "native_worst", "sites", "epsilon",
                "sent_payload_bytes", "busiest_site_bytes", "train_s", "peak_train_vram_bytes", "revision")
        writer = csv.DictWriter(target, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps({k: v for k, v in result.items() if k != "tasks"}))


if __name__ == "__main__":
    main()

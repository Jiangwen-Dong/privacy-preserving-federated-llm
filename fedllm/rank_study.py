"""Compare rank-4 or classifier-only adaptation against rank-8 CLINC150 LoRA."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, stdev

from .clinc_confirmation import DELTA, MARGIN_POINTS, RECIPE, SEEDS, inspect_data, score_case, train_case
from .clipping_study import read_json, save_json
from .model import DEFAULT_LORA_RANK
from .residual_head import calibrate_noise
from .utility_study import choose_cards

PILOT_RANK = 4
METRICS = ("macro_f1", "accuracy", "worst_site_macro_f1")
SCREEN_LOSS_POINTS = 0.50


def make_cases(args, sigma):
    previous = read_json(args.reference / "protocol.json")
    if previous["recipe"] != RECIPE or previous["delta"] != DELTA:
        raise ValueError("Reference study has a different recipe or privacy setting")
    candidate = "head-only" if args.head_only else f"rank{PILOT_RANK}"
    adaptation = {"head_only": True, "lora_rank": DEFAULT_LORA_RANK} if args.head_only else {"lora_rank": PILOT_RANK}
    cases = []
    for seed in SEEDS:
        conditions = (("local", None),) if args.one_time_only else (("local", None), ("ring", None), ("ring", "clipping"))
        for mode, control in conditions:
            cap = None if control else 2
            [reference] = [case for case in previous["cases"]
                           if case["partition"] == args.partition and case["seed"] == seed
                           and case["mode"] == mode and case["cap"] == cap and case["control"] == control]
            if reference["sigma"] != (None if control else sigma):
                raise ValueError("Reference study uses a different noise multiplier")
            name = f"{candidate}-s{seed}-{control or mode}"
            baseline = {**reference, "name": f"rank{DEFAULT_LORA_RANK}-{reference['name']}",
                        "lora_rank": DEFAULT_LORA_RANK, "reused": not args.one_time_only}
            if args.one_time_only:
                baseline["path"] = str(args.output / baseline["name"])
            challenger = {**reference, "name": name, "path": str(args.output / name),
                          **adaptation, "reused": False}
            cases.extend((challenger, baseline) if args.one_time_only and seed % 2 == 0 else (baseline, challenger))
    return cases


def describe(values):
    return {"mean": fmean(values), "sd": stdev(values), "by_seed": dict(zip(SEEDS, values, strict=True))}


def summarize(rows, *, head_only=False, one_time_only=False):
    candidate = "head_only" if head_only else PILOT_RANK

    def get_scores(group, method):
        return [next(row["scores"][method] for row in rows
                     if ("head_only" if row["case"].get("head_only", False) else row["case"]["lora_rank"]) == group
                     and row["case"]["seed"] == seed
                     and method in row["scores"]) for seed in SEEDS]

    methods = ("local", "factor", "effective") if one_time_only else ("local", "factor", "effective", "ring", "clipping")
    scores = {rank: {method: get_scores(rank, method) for method in methods}
              for rank in (candidate, DEFAULT_LORA_RANK)}
    summaries = {rank: {method: {metric: describe([row[metric] for row in values]) for metric in METRICS}
                        for method, values in group.items()}
                 for rank, group in scores.items()}
    differences = {
        method: {metric: describe([100 * (smaller[metric] - reference[metric])
                                  for smaller, reference in zip(scores[candidate][method],
                                                                scores[DEFAULT_LORA_RANK][method], strict=True)])
                 for metric in METRICS}
        for method in methods
    }
    noise_gaps = {rank: {metric: describe([100 * (clip[metric] - dp[metric])
                                         for clip, dp in zip(group["clipping"], group["ring"], strict=True)])
                        for metric in METRICS}
                  for rank, group in scores.items() if "clipping" in group}
    primary = differences["effective"]
    advance = primary["macro_f1"]["mean"] >= MARGIN_POINTS and primary["worst_site_macro_f1"]["mean"] >= 0
    contrast = "head_only_minus_rank8_points" if head_only else "rank4_minus_rank8_points"
    result = {"scores": summaries, contrast: differences,
            "clipping_minus_dp_ring_points": noise_gaps, "primary_method": "effective",
            "advance_to_replication": advance, "rows": rows}
    if one_time_only:
        result["passes_efficiency_validation_screen"] = all(
            change >= -SCREEN_LOSS_POINTS for metric in ("macro_f1", "worst_site_macro_f1")
            for change in primary[metric]["by_seed"].values()
        )
    return result


def run_study(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if version("dp-accounting") != "0.6.0":
        raise ValueError("Study requires dp-accounting 0.6.0")
    audits, lengths = inspect_data(args.source)
    audit = audits[args.partition]
    if audit != read_json(args.reference / f"audit-{args.partition}.json"):
        raise ValueError("Current CLINC150 partition differs from the reference audit")
    save_json(args.output / f"audit-{args.partition}.json", audit)
    head = args.source / "clinc-pilot/public-head"
    head_sha = read_json(head / "calibration.json")["head_sha256"]
    if head_sha != read_json(args.reference / "protocol.json")["head_sha256"]:
        raise ValueError("Current calibrated head differs from the reference")
    sigma = calibrate_noise(audit["shard_sizes"], RECIPE["batch_size"],
                            RECIPE["rounds"] * RECIPE["local_steps"], 2, DELTA)
    cases = make_cases(args, sigma)
    protocol = {"recipe": RECIPE, "lora_alpha_per_rank": 2, "delta": DELTA, "partition": args.partition,
                "head_sha256": head_sha, "dataset_input_lengths": lengths, "heldout_split": "validation",
                "primary_method": "effective", "minimum_gain_points": MARGIN_POINTS, "cases": cases}
    if args.one_time_only:
        protocol["efficiency_screen_loss_points"] = SCREEN_LOSS_POINTS
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing study uses a different locked protocol")
    save_json(protocol_path, protocol)
    pending = [case for case in cases if not case["reused"]
               and not (args.output / f"{case['name']}.training.json").exists()]
    while pending:
        parallel = 1 if args.one_time_only else args.parallel
        cards = choose_cards(min(parallel, len(pending)) * 3, up_to=True)
        if len(cards) < 3:
            cards = choose_cards(3)
        batch = pending[:len(cards) // 3]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [pool.submit(train_case, case, args, head, cards[i * 3:(i + 1) * 3])
                       for i, case in enumerate(batch)]
            for future in futures:
                future.result()
        pending = pending[len(batch):]
    rows = []
    while len(rows) < len(cases):
        cards = choose_cards(min(args.parallel, len(cases) - len(rows)), up_to=True)
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            futures = [pool.submit(score_case, case, "validation", args, head, audit, head_sha, card)
                       for case, card in zip(cases[len(rows):], cards)]
            rows.extend(future.result() for future in futures)
        print(f"Verified validation replay: {len(rows)}/{len(cases)}", flush=True)
    summary = summarize(rows, head_only=args.head_only, one_time_only=args.one_time_only)
    if args.one_time_only:
        summary["timing_runs"] = [read_json(args.output / f"{case['name']}.training.json") for case in cases]
    save_json(args.output / "summary.json", summary)
    print(f"Advance to replication: {summary['advance_to_replication']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Prepared CLINC150 study directory.")
    parser.add_argument("--reference", type=Path, required=True, help="Rank-8 confirmation output directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, choices=(1, 2), default=2)
    parser.add_argument("--head-only", action="store_true", help="Compare a classifier-only update to rank 8.")
    parser.add_argument("--partition", type=int, choices=SEEDS, default=42)
    parser.add_argument("--one-time-only", action="store_true", help="Train both local arms anew and measure one-time utility.")
    args = parser.parse_args()
    if args.one_time_only and not args.head_only:
        parser.error("--one-time-only requires --head-only")
    if not args.one_time_only and args.partition != 42:
        parser.error("The ring and clipping reference matrix is only available on partition 42")
    run_study(args)


if __name__ == "__main__":
    main()

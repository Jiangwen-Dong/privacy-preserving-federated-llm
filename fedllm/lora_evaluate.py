"""Verify saved LoRA checkpoints and evaluate their public-holdout scores."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from .data import (
    BENCHMARKS, MODEL_ID, MODEL_REVISIONS, benchmark_tokenizer, encode_records, manifest_digest, read_benchmark,
    read_records,
)
from .one_time import adapter_digest, mean_effective_tensors, mean_tensors
from .metrics import classification_scores
from .model import DEFAULT_LORA_RANK, build_model, confusion_matrix, logits
from .public_head import initialize_public_head
from .verify import verify_run


def checkpoint_tensors(path, reference, stored_count, *, head_only=False, freeze_lora_a=False):
    stored = load_file(path / "adapter/adapter_model.safetensors")
    if stored.keys() != reference.keys() or sum(weight.numel() for weight in stored.values()) != stored_count:
        raise ValueError(f"Expected the same adapter tensors as in the live model at {path}")
    for key, tensor in stored.items():
        if tensor.shape != reference[key].shape or tensor.dtype != torch.float32 or not tensor.isfinite().all():
            raise ValueError(f"Invalid adapter tensor {key} at {path}")
        if (head_only and ".lora_" in key) or (freeze_lora_a and ".lora_A." in key):
            torch.testing.assert_close(tensor, reference[key].cpu(), rtol=0, atol=0)
    return stored


def install_tensors(model, tensors):
    result = set_peft_model_state_dict(model, dict(tensors))
    if result.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint tensors: {result.unexpected_keys}")
    reloaded = get_peft_model_state_dict(model)
    for key, tensor in tensors.items():
        torch.testing.assert_close(reloaded[key].cpu(), tensor, rtol=0, atol=0)


def site_macro_f1(confusion, label_counts):
    support = confusion.sum(dim=1)
    if label_counts.shape != support.shape or (label_counts < 0).any() or label_counts.sum() <= 0:
        raise ValueError("Invalid site label counts for the public benchmark")
    if ((label_counts > 0) & (support == 0)).any():
        raise ValueError("Public holdout has no examples for a site intent")
    weighted = confusion.double() / support.clamp_min(1)[:, None] * label_counts[:, None]
    denominator = weighted.sum(dim=0) + weighted.sum(dim=1)
    present = label_counts > 0
    return (2 * weighted.diag()[present] / denominator[present]).mean().item()


def load_replay_audit(path, reports):
    digests = {report["config"].get("partition_audit_sha256") for report in reports}
    if len(digests) != 1:
        raise ValueError("Client reports disagree on the training partition audit")
    expected = digests.pop()
    audit = json.loads(path.read_text(encoding="utf-8")) if path is not None else None
    if expected is not None and (audit is None or manifest_digest(audit) != expected):
        raise ValueError("Replay requires the same partition audit used during training")
    return audit


def replay_label_counts(audit, benchmark, reports):
    counts = torch.tensor(audit["label_counts"])
    shard_sizes = benchmark["shard_sizes"]
    if (counts.shape != (len(shard_sizes), len(benchmark["label_names"]))
            or counts.sum(dim=1).tolist() != shard_sizes or (counts < 0).any()):
        raise ValueError("Expected one public label histogram per benchmark shard")
    shards = [report["config"].get("shard_id", report["config"]["node"]) for report in reports]
    if len(set(shards)) != len(shards) or any(shard < 0 or shard >= len(shard_sizes) for shard in shards):
        raise ValueError("Checkpoint shard IDs must refer to distinct benchmark shards")
    return counts[shards]


def evaluate_run(args):
    paths = sorted(args.run_dir.glob("node-*/metrics.json"), key=lambda path: int(path.parent.name[5:]))
    if not paths:
        raise ValueError("No saved training reports")
    reports = [json.loads(path.read_text()) for path in paths]
    config = reports[0]["config"]
    task = config["task"]
    if task not in BENCHMARKS or config["freeze_intent_head"] or not config["public_head_sha256"]:
        raise ValueError("Expected warm-start benchmark LoRA with a trainable intent head")
    if len(paths) != config["world_size"]:
        raise ValueError("Missing client checkpoints")
    privacy = None if config["no_dp"] else verify_run(args.run_dir)
    benchmark = read_benchmark(args.data_dir, task)
    digest = manifest_digest(benchmark)
    if config.get("benchmark_sha256", digest) != digest:
        raise ValueError("Checkpoint benchmark differs from the requested public split")
    if config.get("partition_seed") != benchmark.get("partition_seed", benchmark["seed"]):
        raise ValueError("Checkpoint partition seed differs from the requested partition")
    split = args.split or config["eval_split"]
    audit = load_replay_audit(args.partition_audit, reports)
    if audit is not None and audit["partition_seed"] != config["partition_seed"]:
        raise ValueError("Public partition audit belongs to a different partition")
    model_id = config.get("model", MODEL_ID)
    revision = MODEL_REVISIONS.get(model_id)
    if revision is None or config.get("model_revision", revision) != revision:
        raise ValueError("The checkpoint model revision is not supported by this evaluator")
    tokenizer = benchmark_tokenizer(model_id)
    company_split = benchmark.get("partition_kind") == "company_time"
    public_example = getattr(args, "public_example", False)
    if public_example and (task not in {"banking77", "clinc150"} or config["mode"] == "local"):
        raise ValueError("The public example requires a shared Banking77 or CLINC150 model")
    if company_split:
        if audit is None or manifest_digest(audit) != benchmark["audit_sha256"]:
            raise ValueError("Company replay requires the prepared audit")
        shards = [report["config"]["shard_id"] for report in reports]
        site_sets = [encode_records(read_records(args.data_dir / f"node-{site}/{split}.jsonl",
                                                 audit["site_split_sha256"][split][site]),
                                    tokenizer, config["max_length"]) for site in shards]
    else:
        checksum = None if audit is None else audit["public_sha256"][split]
        if audit is not None and not isinstance(checksum, str):
            raise ValueError("Public partition audit is missing the evaluation split checksum")
        rows = read_records(args.data_dir / f"public/{split}.jsonl", checksum)
        test = encode_records(rows, tokenizer, config["max_length"])
    device = torch.device(args.device)
    torch.manual_seed(config["seed"])
    data = SimpleNamespace(label_names=benchmark["label_names"], pad_token_id=tokenizer.pad_token_id,
                           benchmark=benchmark)
    freeze_a = config.get("freeze_lora_a", False)
    model = build_model(task, data, device, lora_rank=config.get("lora_rank", DEFAULT_LORA_RANK), freeze_lora_a=freeze_a,
                        model_id=model_id)
    head_only = config.get("head_only", False)
    calibration_length = config.get("public_head_max_length") or config["max_length"]
    head_digest = initialize_public_head(model, data, args.public_head, calibration_length, head_only=head_only,
                                         model_id=model_id)
    if head_digest != config["public_head_sha256"]:
        raise ValueError("Run and public initialization differ")
    reference = get_peft_model_state_dict(model)
    if sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != config["trainable_parameters"]:
        raise ValueError("Checkpoint trainable parameter count differs from the replay model")
    stored_count = sum(weight.numel() for weight in reference.values())
    checkpoints = [
        checkpoint_tensors(path.parent, reference, stored_count, head_only=head_only, freeze_lora_a=freeze_a) for path in paths
    ]
    if config["mode"] == "one-time":
        for state, report in zip(checkpoints, reports, strict=True):
            if adapter_digest(state) != report["summary"]["release_receipt"]["adapter_sha256"]:
                raise ValueError("Checkpoint differs from the confirmed one-time release")
    classes = len(data.label_names)
    counts = None if audit is None else replay_label_counts(audit, benchmark, reports)

    def score(tensors, sites):
        install_tensors(model, tensors)
        if company_split:
            matrices = [confusion_matrix(model, site_sets[site], classes, device, config["eval_batch_size"],
                                         None, config["seed"]) for site in sites]
            return {**classification_scores(torch.stack(matrices).sum(dim=0)),
                    "site_macro_f1": [classification_scores(matrix)["macro_f1"] for matrix in matrices]}
        confusion = confusion_matrix(model, test, classes, device, config["eval_batch_size"], None, config["seed"])
        result = classification_scores(confusion)
        if counts is not None:
            result["site_macro_f1"] = [site_macro_f1(confusion, counts[site]) for site in sites]
        return result

    result = {"mode": config["mode"], "split": split, "privacy": privacy,
              "training_partition_audit_sha256": config.get("partition_audit_sha256"),
              "seed": config["seed"], "partition_seed": config["partition_seed"]}
    if getattr(args, "score_public_head", False):
        result["public_head"] = score({key: weight.cpu().clone() for key, weight in reference.items()},
                                      range(len(paths)))
    check_logged_scores = (split == config["eval_split"] and config["eval_limit"] is None
                           and args.device == config["device"])
    if config["mode"] == "local":
        scores = [score(weights, [rank]) for rank, weights in enumerate(checkpoints)]
        average = mean_tensors(checkpoints)
        if head_only or freeze_a:
            frozen = ".lora_" if head_only else ".lora_A."
            average.update({key: value for key, value in checkpoints[0].items() if frozen in key})
        result.update(clients=scores, one_time_average=score(average, range(len(paths))))
        if getattr(args, "effective_average", False):
            if head_only or freeze_a:
                result["one_time_effective_average"] = result["one_time_average"]
                result["effective_average_relative_error"] = 0.0
            else:
                tensors, relative_error = mean_effective_tensors(checkpoints)
                result["one_time_effective_average"] = score(tensors, range(len(paths)))
                result["effective_average_relative_error"] = relative_error
    else:
        maximum_difference = 0.0
        for peer in checkpoints[1:]:
            for key, weight in checkpoints[0].items():
                torch.testing.assert_close(peer[key], weight, rtol=1e-5, atol=1e-6)
                maximum_difference = max(maximum_difference, (peer[key] - weight).abs().max().item())
        shared = score(checkpoints[0], range(len(paths)))
        result.update(shared=shared, max_peer_difference=maximum_difference)
        scores = [shared]
        if check_logged_scores:
            if company_split:
                scores = [score(peer, [rank]) for rank, peer in enumerate(checkpoints)]
            else:
                scores.extend(score(peer, ()) for peer in checkpoints[1:])
    if check_logged_scores:
        for observed, report in zip(scores, reports, strict=True):
            for key in ("macro_f1", "accuracy"):
                expected = report["summary"][key]
                if not math.isclose(observed[key], expected, abs_tol=1e-7):
                    rank = report["config"]["node"]
                    raise ValueError(
                        f"Rank {rank} reloaded {key} ({observed[key]:.9f}) differs from "
                        f"its logged score ({expected:.9f})"
                    )
    if public_example:
        install_tensors(model, checkpoints[0])
        ids, mask, target = test[:1]
        with torch.no_grad():
            prediction = logits(model, ids, mask, device).argmax(dim=-1).item()
        result["public_example"] = {
            "text": rows[0]["text"], "expected": data.label_names[target.item()],
            "predicted": data.label_names[prediction],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--public-head", type=Path, required=True)
    parser.add_argument("--partition-audit", type=Path, help="Public split hashes and site label histograms.")
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--effective-average", action="store_true",
                        help="Also score an equal-weight effective LoRA mean compressed to the original rank.")
    parser.add_argument("--score-public-head", action="store_true",
                        help="Also score the public initialization before installing any trained adapter.")
    parser.add_argument("--public-example", action="store_true",
                        help="Report one prediction from a public Banking77 or CLINC150 holdout.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(evaluate_run(args), indent=2))


if __name__ == "__main__":
    main()

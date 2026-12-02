"""Pair June predictions by calendar day to estimate holdout uncertainty for fixed checkpoints."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from .data import benchmark_tokenizer, encode_records, manifest_digest, read_benchmark, read_records
from .lora_evaluate import install_tensors
from .metrics import classification_scores
from .model import build_model, logits
from .one_time import adapter_digest
from .verify import verify_run


def paired_intervals(matrices, *, draws=10000, seed=42):
    """Input axes are arm, June day, site, true class and predicted class."""
    def f1(confusions):
        denominator = confusions.sum(axis=-1) + confusions.sum(axis=-2)
        return (2 * confusions.diagonal(axis1=-2, axis2=-1) / denominator.clip(min=1)).mean(axis=-1)

    def differences(per_site):
        pooled = f1(per_site.sum(axis=-3))
        worst = f1(per_site).min(axis=-1)
        return 100 * np.stack((pooled[0] - pooled[1], worst[0] - worst[1]), axis=-1)

    n_days = matrices.shape[1]
    counts = np.random.default_rng(seed).multinomial(n_days, np.full(n_days, 1 / n_days), size=draws)
    sampled = np.einsum("rd,adsij->arsij", counts, matrices)
    if (sampled.sum(axis=(-1, -2)) == 0).any():
        raise ValueError("Day resampling produced an empty company holdout")
    interval = np.quantile(differences(sampled), [0.025, 0.975], axis=0)
    estimates = differences(matrices.sum(axis=1))
    return {metric: {"difference_points": float(estimates[i]), "ci95_points": interval[:, i].tolist()}
            for i, metric in enumerate(("pooled", "worst_site"))}


@torch.no_grad()
def study(data, study_root, device):
    audit = json.loads((data / "audit.json").read_text())
    benchmark = read_benchmark(data, "cfpb")
    if manifest_digest(audit) != benchmark["audit_sha256"]:
        raise ValueError("Unexpected company audit")
    tokenizer = benchmark_tokenizer()
    labels = benchmark["label_names"]
    classes = len(labels)
    model_data = SimpleNamespace(label_names=labels, pad_token_id=tokenizer.pad_token_id)
    sets = []
    for site in range(len(benchmark["companies"])):
        digest = audit["site_split_sha256"]["validation"][site]
        rows = read_records(data / f"node-{site}/validation.jsonl", digest)
        meta = json.loads((data / f"node-{site}/validation-days.json").read_text())
        if (meta["validation_sha256"] != digest or len(meta["days"]) != len(rows)
                or any(not d.startswith("2024-06-") for d in meta["days"])):
            raise ValueError("June day groups differ from the validation split")
        days = torch.tensor([int(d[-2:]) - 1 for d in meta["days"]])
        if days.min() < 0 or days.max() >= 30:
            raise ValueError("Invalid June day")
        sets.append((encode_records(rows, tokenizer, 256), days))
    results = {}
    for run_seed, folder, prefix in [(42, study_root, ""), (43, study_root / "paired-local", "paired-")]:
        model = build_model("cfpb", model_data, device).eval()
        matrices = np.zeros((2, 30, len(sets), classes, classes), dtype=np.int64)
        for arm, name in enumerate(("head-only", "rank8")):
            run = folder / (prefix + name)
            ledger = verify_run(run)
            cfg = json.loads((run / "node-0/metrics.json").read_text())["config"]
            if (cfg["partition_audit_sha256"] != manifest_digest(audit) or cfg["max_length"] != 256
                    or cfg["eval_split"] != "validation" or cfg["seed"] != run_seed):
                raise ValueError("Unexpected development checkpoint")
            tensors = load_file(run / "node-0/adapter/adapter_model.safetensors")
            if adapter_digest(tensors) != ledger["release_receipt"]["adapter_sha256"]:
                raise ValueError("Unconfirmed checkpoint")
            install_tensors(model, tensors)
            for site, (dataset, days) in enumerate(sets):
                bins = torch.zeros(30 * classes * classes, dtype=torch.int64)
                for ids in torch.arange(len(dataset)).split(cfg["eval_batch_size"]):
                    tokens, mask, target = dataset[ids]
                    pred = logits(model, tokens, mask, device).argmax(-1).cpu()
                    bins += torch.bincount((days[ids] * classes + target) * classes + pred, minlength=len(bins))
                matrices[arm, :, site] = bins.view(30, classes, classes).numpy()
            if cfg["device"] == device.type:
                expected = json.loads((folder / (prefix + name + ".json")).read_text())["scores"]["shared"]
                per_site = torch.from_numpy(matrices[arm].sum(axis=0))
                actual = classification_scores(per_site.sum(dim=0))
                if (actual["eval_examples"] != expected["eval_examples"] or
                        abs(actual["macro_f1"] - expected["macro_f1"]) > 1e-7 or
                        not np.allclose([classification_scores(m)["macro_f1"] for m in per_site],
                                        expected["site_macro_f1"], rtol=0, atol=1e-7)):
                    raise ValueError("Day-grouped predictions differ from the verified June replay")
        results[run_seed] = paired_intervals(matrices)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(study(args.data, args.study, torch.device(args.device)), indent=2))

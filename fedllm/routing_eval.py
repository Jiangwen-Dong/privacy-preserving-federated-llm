"""Re-evaluate a public warm start or a verified generative adapter on the full validation set."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .causal import RoutingCodec, build_generator, predict, routing_scores
from .data import MODEL_REVISIONS, manifest_digest, read_benchmark, read_records
from .idle_run import check_devices
from .lora_evaluate import install_tensors
from .one_time import adapter_digest
from .public_sft import check_weights, load_start
from .routing_data import TASKS, write_json


def score_predictions(labels, predictions, reference, native):
    classes = len(reference["label_counts"][0])
    if predictions.numel() != labels.numel():
        raise ValueError("Evaluation must cover all validation examples")
    result = routing_scores(labels, predictions, classes)
    for tag, audit in (("reference", reference), ("native", native)):
        sites = [routing_scores(labels, predictions, classes, counts)["macro_f1"]
                 for counts in audit["label_counts"]]
        result[f"{tag}_sites"] = sites
        result[f"{tag}_worst"] = min(sites)
    return {**result, "examples": len(labels), "prediction_sha256": manifest_digest(predictions.tolist())}


class Evaluation:
    def __init__(self, source, task, model_id, warm, device):
        self.device = device
        self.benchmark = read_benchmark(source, task)
        self.audit = json.loads((source / "audit.json").read_text())
        self.codec = RoutingCodec(model_id, task, self.benchmark["label_names"])
        rows = read_records(source / "public/validation.jsonl", self.audit["public_sha256"]["validation"])
        if len(rows) != self.benchmark["validation_records"]:
            raise ValueError("Truncated validation set")
        self.validation = self.codec.encode(rows)
        self.model = build_generator(model_id, device)
        self.public = load_start(self.model, warm, self.codec, self.benchmark, self.audit)
        self.start = load_file(warm / "adapter.safetensors")

    def install(self, weights):
        check_weights(self.model, weights)
        for name, tensor in self.start.items():
            if ".lora_A." in name and not torch.equal(weights[name], tensor):
                raise ValueError("Frozen public LoRA A changed")
        install_tensors(self.model, weights)

    def evaluate(self, output, native, *, modes=("raw", "constrained")):
        scores = {}
        for mode in modes:
            predictions = predict(self.model, self.codec, self.validation, self.device, constrained=mode == "constrained")
            scores[mode] = score_predictions(self.validation.tensors[-1], predictions, self.audit, native)
            write_json(output / f"{mode}.json", predictions.tolist())
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", choices=MODEL_REVISIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    visible = check_devices(1)
    evaluator = Evaluation(args.reference, args.task, args.model, args.warm, torch.device("cuda", 0))
    args.output.mkdir(parents=True, exist_ok=False)
    scores = evaluator.evaluate(args.output, evaluator.audit)
    if scores["raw"]["prediction_sha256"] != evaluator.public["prediction_sha256"]:
        raise ValueError("Public calibration validation predictions changed on replay")
    report = {"public_adapter_sha256": adapter_digest(evaluator.start), "scores": scores, "gpu_uuids": visible}
    write_json(args.output / "verified.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

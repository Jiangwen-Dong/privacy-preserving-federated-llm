"""Replay Flower SecAgg+ on previously released one-time DP states and public evaluation inputs."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from check_secagg import simulate
from fedllm.causal import predict, routing_scores
from fedllm.data import manifest_digest
from fedllm.idle_run import check_devices
from fedllm.routing_data import write_json
from fedllm.routing_plan import find_trial
from fedllm.routing_robustness import blended_state
from fedllm.routing_stress import load_reference

CLIP_RANGE = .01


def offsets(states, public):
    names = sorted(k for k in public if ".lora_B." in k)
    if not names or any(s.keys() != public.keys() for s in states):
        raise ValueError("Expected the same LoRA layout")
    for state in states:
        if any(not torch.equal(state[k], public[k]) for k in public if k not in names):
            raise ValueError("A frozen public tensor changed")
    vectors = {i: torch.cat([(state[k] - public[k]).flatten() for k in names]).numpy()
               for i, state in enumerate(states, 1)}

    def restore(average):
        parts = torch.from_numpy(average).split([public[k].numel() for k in names])
        return {**public, **{k: public[k] + part.view_as(public[k]) for k, part in zip(names, parts, strict=True)}}

    return vectors, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    devices = check_devices(1)
    root, run_id = args.root, args.run_id
    trial, digest = find_trial(root / "campaign", run_id)
    task = trial["task"]
    if trial["mode"] != "one-time" or trial["kind"] != "reference" or len(trial["sizes"]) != 3:
        raise ValueError("Requires a verified three-site one-time release")
    evaluator, variant, adapter = load_reference(root, task, "0.5B", run_id)
    folder = root / "campaign" / run_id
    receipt = json.loads((folder / "verified.json").read_text())
    if (receipt["status"] != "verified" or receipt["trial"] != trial or receipt["adapter_sha256"] != adapter
            or receipt["campaign_sha256"] != digest):
        raise ValueError("Unverified one-time checkpoint")
    states = [load_file(folder / f"node-{i}/local.safetensors") for i in range(3)]
    vectors, restore = offsets(states, evaluator.start)
    if any(len(x) != receipt["coordinates"] for x in vectors.values()):
        raise ValueError("Incorrect release dimension")
    labels = evaluator.validation.tensors[-1]
    classes = len(evaluator.codec.answers)

    def evaluate(state):
        evaluator.install(state)
        return predict(evaluator.model, evaluator.codec, evaluator.validation, evaluator.device)

    direct = evaluate(load_file(folder / "node-0/adapter/adapter_model.safetensors"))
    if manifest_digest(direct.tolist()) != receipt["scores"]["raw"]["prediction_sha256"]:
        raise ValueError("Original one-time predictions failed to replay")
    prior = json.loads((root / "robustness" / f"{run_id}.json").read_text())["results"]["without_site"]
    references = {(): direct}
    for omitted in range(3):
        reference = blended_state(states, [int(i != omitted) for i in range(3)])
        reference_pred = evaluate(reference)
        if manifest_digest(reference_pred.tolist()) != prior[omitted]["prediction_sha256"]:
            raise ValueError("Two-site control does not match the earlier replay")
        references[(omitted,)] = reference_pred

    cases = []
    for bits, missing in ((16, ()), (20, ()), (20, (0,)), (20, (1,)), (20, (2,)), (20, (1, 2))):
        started = perf_counter()
        mean, check = simulate(vectors, dropped={site+1 for site in missing}, clipping_range=CLIP_RANGE, bits=bits)
        entry = {"bits": bits, "absent_ranks": list(missing), "simulation_s": perf_counter()-started, **check}
        if mean is not None:
            reference = references[missing]
            predicted = evaluate(restore(mean))
            before = routing_scores(labels, reference, classes)
            after = routing_scores(labels, predicted, classes)
            entry.update(changed_predictions=int((predicted != reference).sum()), examples=len(labels),
                         direct=before, secure=after, f1_change_points=100 * (after["macro_f1"] - before["macro_f1"]))
        cases.append(entry)
    report = {"run_id": run_id, "adapter_sha256": adapter, "gpu_uuids": devices, "variant": variant,
              "mode": "single_process_replay_of_released_dp_offsets", "flower_version": version("flwr"),
              "threshold": 2, "coordinates": len(vectors[1]), "range": CLIP_RANGE, "cases": cases}
    directory = root / "secagg"
    directory.mkdir(exist_ok=True)
    write_json(directory / f"{run_id}.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

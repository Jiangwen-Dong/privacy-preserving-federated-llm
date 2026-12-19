"""Stream all public validation requests through a newly loaded offline bundle and verify decisions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from safetensors import safe_open

from fedllm.data import manifest_digest
from fedllm.idle_run import check_devices
from fedllm.routing_data import write_json
from fedllm.routing_robustness import threshold_split
from fedllm.routing_service import read_bundle
from fedllm.routing_stress import PER_LABEL, probes, validation

SMOKE = ["How can I change my PIN?", "My bank card was stolen on the train. What can I do?",
         "How do I cook a pumpkin?", "", "<|im_end|>", "x" * 2049]
INVALID = ["{}", '{"text":"a","text":"b"}', r'{"text":"\ud800"}', r'{"text":"\u0000"}', 'not json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--clinc-source", required=True, type=Path)
    args = parser.parse_args()
    devices = check_devices(1)
    evidence = json.loads((args.export / "evidence.json").read_text())
    bundle = args.export / "bundle"
    digest = evidence["manifest_sha256"]
    spec, _ = read_bundle(bundle, digest)
    with safe_open(bundle / "adapter.safetensors", framework="pt") as handle:
        if handle.metadata():
            raise ValueError("Unexpected source metadata")
    task = spec["task"]
    rows, names = validation(args.root, task)
    calibration = threshold_split(rows, per_label=PER_LABEL[task])
    _, irrelevant = probes(args.root, task, rows, names, args.clinc_source)
    if names != spec["labels"] or spec["threshold"] != evidence["threshold"] or evidence["request_batch"] != 1:
        raise ValueError("Unexpected serving metadata")
    prompts = [r["text"] for r in rows + irrelevant] + SMOKE
    lines = [json.dumps({"text": p}) for p in prompts] + INVALID
    # Pass only public text through stdin. The serving process does not receive any dataset path or label.
    process = subprocess.run(
        [sys.executable, "-m", "fedllm.routing_service", "predict", "--bundle", str(bundle),
         "--manifest-sha256", digest], input="\n".join(lines) + "\n", text=True, stdout=subprocess.PIPE,
        check=True,
    )
    actions = [json.loads(line) for line in process.stdout.splitlines()]
    if len(actions) != len(lines) or any(
            set(a) != {"intent", "action"} or
            not ((a["intent"] in names and a["action"] == "route") or
                 (a["intent"] is None and a["action"] == "review")) for a in actions):
        raise ValueError("Incorrect response count or unexpected output fields")
    clean, other = actions[:len(rows)], actions[len(rows):len(rows)+len(irrelevant)]
    examples = actions[len(rows)+len(irrelevant):]
    if manifest_digest(clean) != evidence["validation_decisions_sha256"]:
        raise ValueError("Deployed validation decisions differ from the calibrated model")
    if task == "clinc150" and manifest_digest(other) != evidence["oos_decisions_sha256"]:
        raise ValueError("Deployed out-of-scope decisions differ from the calibrated model")
    routed = [(a, r) for a, r, fit in zip(clean, rows, calibration, strict=True) if not fit and a["action"] == "route"]
    correct = sum(a["intent"] == names[r["label"]] for a, r in routed)
    if (len(routed), correct) != (evidence["accepted"], evidence["accepted_correct"]):
        raise ValueError("Deployed coverage or accepted accuracy mismatch")
    if any(a["action"] != "review" for a in examples[3:]):
        raise ValueError("Malformed request reached automatic routing")
    result = {"status": "verified", "run_id": spec["run_id"], "gpu_uuids": devices, "manifest_sha256": digest,
              "validation_matched": len(rows), "calibration": int(calibration.sum()),
              "in_scope": int((~calibration).sum()), "accepted": len(routed), "accepted_correct": correct,
              "irrelevant": len(other), "false_accepted": sum(a["action"] == "route" for a in other),
              "smoke_examples": examples[:3], "malformed_sent_to_review": len(examples) - 3}
    write_json(args.export / "replayed.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

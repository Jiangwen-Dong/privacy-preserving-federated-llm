"""Check a completed run's DP ledger without accessing training data."""

import argparse
import json
import math
from pathlib import Path

from .privacy import PrivacyLedger


def verify_run(root):
    paths = sorted(Path(root).glob("node-*/metrics.json"))
    if not paths:
        raise ValueError("No node metrics found")
    budgets = {}
    shared_config = None
    reported_maximums = []
    release_receipt = None
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        config, summary = report["config"], report["summary"]
        node = config["node"]
        if node in budgets or path.parent.name != f"node-{node}":
            raise ValueError(f"{path}: inconsistent node identity")
        if config["no_dp"] or config.get("clip_only", False):
            raise ValueError(f"{path}: this run has DP disabled")
        keys = ("world_size", "task", "mode", "seed", "rounds", "local_steps",
                "batch_size", "clip", "noise_multiplier", "delta", "max_epsilon")
        common = {key: config[key] for key in keys}
        common["model"] = config.get("model")
        common["model_revision"] = config.get("model_revision")
        common["lora_rank"] = config.get("lora_rank", 8)
        common["public_head_sha256"] = config.get("public_head_sha256")
        common["max_length"] = config.get("max_length")
        common["public_head_max_length"] = config.get("public_head_max_length") or config.get("max_length")
        common["lr"] = config.get("lr")
        common["freeze_intent_head"] = config.get("freeze_intent_head", False)
        common["head_only"] = config.get("head_only", False)
        common["freeze_lora_a"] = config.get("freeze_lora_a", False)
        common["compare_local"] = config.get("compare_local", False)
        common["release_run_id"] = config.get("release_run_id")
        common["release_max_epsilon"] = config.get("release_max_epsilon")
        common["feature_view"] = config.get("feature_view")
        common["public_basis_sha256"] = config.get("public_basis_sha256")
        common["benchmark_sha256"] = config.get("benchmark_sha256")
        common["partition_audit_sha256"] = config.get("partition_audit_sha256")
        for field in ("campaign_sha256", "training_fingerprint", "public_adapter_sha256",
                      "rollouts", "rollout_prompts", "space", "objective", "revision",
                      "trainable_parameters"):
            common[field] = config.get(field)
        if shared_config is None:
            shared_config = common
        elif common != shared_config:
            raise ValueError(f"{path}: shared run configuration mismatch")

        ledger = PrivacyLedger(
            config["train_examples"], config["batch_size"], config["clip"],
            config["noise_multiplier"], config["delta"],
        )
        expected = [
            (round_no, round_no * config["local_steps"])
            for round_no in range(1, config["rounds"] + 1)
        ]
        observed = [(row["round"], row["completed_private_steps"]) for row in report["rounds"]]
        if not expected or observed != expected:
            raise ValueError(f"{path}: private step ledger is incomplete or inconsistent")
        ledger.steps = observed[-1][1]
        if config["mode"] == "chunked-ring":
            nodes = config["world_size"]
            chunk_size = (config["trainable_parameters"] + nodes - 1) // nodes
            expected_bytes = 8 * (nodes - 1) * chunk_size
            if (nodes < 2 or not config.get("release_run_id") or chunk_size < 1
                    or any(r["sent_payload_bytes"] != expected_bytes
                           or r["received_payload_bytes"] != expected_bytes for r in report["rounds"])):
                raise ValueError(f"{path}: inconsistent chunked-ring payload")
        if config["mode"] == "one-time":
            receipt = summary.get("release_receipt") or {}
            fingerprint = receipt.get("adapter_sha256", "")
            expected_sends = [0] * (config["rounds"] - 1) + [
                4 * config["trainable_parameters"] * (config["world_size"] - 1 if node == 0 else 1)]
            if (not config.get("release_run_id") or receipt.get("run_id") != config["release_run_id"]
                    or receipt.get("through_step") != ledger.steps or receipt.get("sites") != config["world_size"]
                    or len(fingerprint) != 64 or any(ch not in "0123456789abcdef" for ch in fingerprint)
                    or [r["sent_payload_bytes"] for r in report["rounds"]] != expected_sends
                    or [r["received_payload_bytes"] for r in report["rounds"]] != expected_sends
                    or (release_receipt is not None and release_receipt != receipt)):
                raise ValueError(f"{path}: inconsistent one-time release receipt or payload")
            release_receipt = receipt
        if summary["privacy"] != ledger.evidence() or summary["delta"] != ledger.delta:
            raise ValueError(f"{path}: DP mechanism evidence mismatch")
        epsilon = ledger.epsilon_after(ledger.steps)
        if not math.isclose(summary["epsilon"], epsilon, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f"{path}: reported ε does not match recomputation")
        if config["max_epsilon"] is not None and epsilon > config["max_epsilon"]:
            raise ValueError(f"{path}: ε exceeds the requested budget")
        budgets[node] = epsilon
        reported_maximums.append(summary["max_epsilon"])

    if set(budgets) != set(range(shared_config["world_size"])):
        raise ValueError("Metrics are missing for one or more nodes")
    maximum = max(budgets.values())
    if not all(math.isclose(value, maximum, rel_tol=1e-8, abs_tol=1e-10)
               for value in reported_maximums):
        raise ValueError("Reported federation ε does not equal the maximum node ε")
    return {
        **({"release_receipt": release_receipt} if release_receipt else {}),
        "per_node_epsilon": budgets,
        "epsilon": maximum,
        "delta": shared_config["delta"],
        "adjacency": "replace_one_record_in_one_fixed_disjoint_client",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    try:
        print(json.dumps(verify_run(args.run_dir), indent=2))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Privacy verification failed: {error}\n")


if __name__ == "__main__":
    main()

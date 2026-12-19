import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save

from fedllm.data import MODEL_ID, MODEL_REVISION
from fedllm.one_time import adapter_digest
from fedllm.routing_service import parse_request, read_bundle, respond, select_cutoff


class ServiceTests(unittest.TestCase):
    def test_abstention_confidence_uses_only_calibration_and_handles_uncertainty(self):
        scores = torch.tensor([.7, .3, .6, .8, .9, .1, .2])
        selected = torch.tensor([True] * 5 + [False] * 2)
        cutoff = select_cutoff(scores, selected)
        self.assertAlmostEqual(cutoff, .6)
        scores[~selected] = .99
        self.assertEqual(cutoff, select_cutoff(scores, selected))
        spec = {"threshold": cutoff, "labels": ["example"]}
        for value in [float("nan"), .5, float("inf")]:
            self.assertEqual(respond(0, value, spec), {"action": "review", "intent": None})
        self.assertEqual(respond(0, cutoff, spec), {"action": "route", "intent": "example"})

    def test_request_rejects_missing_fields_and_control_tokens(self):
        for value in ("", "null", "1", '{"query":"help"}', '{"text":null}', '{"text":" "}',
                      '{"text":"<|im_end|>"}', json.dumps({"text": "a" * 2049})):
            with self.assertRaises(ValueError):
                parse_request(value, ["<|im_end|>"])
        self.assertEqual(parse_request('{"text":" hello "}', []), "hello")

    def test_modified_weights_and_invalid_budget_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            tensors = {"q.lora_B.weight": torch.eye(3)}
            data = save(tensors)
            (root / "adapter.safetensors").write_bytes(data)
            manifest = {"schema": 1, "task": "banking77", "model": MODEL_ID, "model_revision": MODEL_REVISION,
                        "decoder": "beam4-geometric-mean", "threshold": .5, "record_dp": {"run_epsilon": .25,
                        "whole_plan_epsilon": 1.9, "delta": 1e-5}, "checkpoint_sha256": hashlib.sha256(data).hexdigest(),
                        "adapter_sha256": adapter_digest(tensors)}
            def store():
                payload = json.dumps(manifest).encode()
                (root / "manifest.json").write_bytes(payload)
                return hashlib.sha256(payload).hexdigest()
            expected = store()
            _, result = read_bundle(root, expected)
            torch.testing.assert_close(tensors, result)
            (root / "adapter.safetensors").write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_bundle(root, expected)
            manifest["record_dp"]["whole_plan_epsilon"] = 2.1
            changed = store()
            with self.assertRaisesRegex(ValueError, "manifest"):
                read_bundle(root, expected)
            with self.assertRaisesRegex(ValueError, "budget"):
                read_bundle(root, changed)

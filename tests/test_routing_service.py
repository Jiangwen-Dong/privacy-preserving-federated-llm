import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save

from fedllm.data import MODEL_ID, MODEL_REVISION, manifest_digest
from fedllm.one_time import adapter_digest
from fedllm.routing_service import (LABELS_SHA256, SCHEMA, decisions, parse_request, read_bundle,
                                   respond, select_cutoff, service_scores)


class ServiceTests(unittest.TestCase):
    def test_export_uses_the_single_request_path_and_same_normalization(self):
        codec = SimpleNamespace(tokenizer=SimpleNamespace(all_special_tokens=["<eos>"]),
                                encode=lambda records: records)
        evaluator = SimpleNamespace(codec=codec, model=None, device="cpu")
        seen = []

        def infer(model, codec, data, device):
            self.assertEqual(len(data), 1)
            seen.append(data[0]["text"])
            return torch.tensor([0]), torch.tensor([1 / len(seen)])

        with patch("fedllm.routing_service.decide", side_effect=infer):
            predicted, scores = service_scores(evaluator, ["  one", "two "])
            self.assertEqual(seen, ["one", "two"])
            self.assertEqual(decisions(predicted, scores, ["test"], .7),
                             [{"action": "route", "intent": "test"}, {"action": "review", "intent": None}])
            with self.assertRaises(ValueError):
                service_scores(evaluator, ["<eos>"])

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
        for index in (-1, 1):
            self.assertEqual(respond(index, cutoff, spec)["action"], "review")
        self.assertAlmostEqual(select_cutoff(scores, selected, .4), .8)
        for value in (0., float("nan"), 1.01):
            with self.assertRaises(ValueError):
                select_cutoff(scores, selected, value)

    def test_request_rejects_missing_fields_and_control_tokens(self):
        for value in ("", "null", "1", '{"query":"help"}', '{"text":null}', '{"text":" "}',
                      '{"text":"<|im_end|>"}', json.dumps({"text": "a" * 2049}), '{"text":"a","text":"b"}',
                      r'{"text":"\ud800"}', r'{"text":"\u0000"}', '[{"text":"hello"}]'):
            with self.assertRaises(ValueError):
                parse_request(value, ["<|im_end|>"])
        self.assertEqual(parse_request('{"text":" hello "}', []), "hello")

    @patch.dict(LABELS_SHA256, {"banking77": manifest_digest(["example"])})
    def test_modified_weights_and_invalid_budget_rejected(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            tensors = {"q.lora_B.weight": torch.eye(3)}
            data = save(tensors)
            (root / "adapter.safetensors").write_bytes(data)
            manifest = {"schema": SCHEMA, "task": "banking77", "model": MODEL_ID, "model_revision": MODEL_REVISION,
                        "purpose": "public routing demonstration", "labels": ["example"], "revision": "123abcd",
                        "run_id": "banking77-sft-42", "codec_sha256": "f" * 64, "request_batch": 1,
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
            manifest["request_batch"] = 32
            with self.assertRaises(ValueError):
                read_bundle(root, store())
            manifest["request_batch"] = 1
            manifest["campaign_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "fields"):
                read_bundle(root, store())
            del manifest["campaign_sha256"]
            manifest["record_dp"]["shard"] = "private"
            with self.assertRaises(ValueError):
                read_bundle(root, store())
            del manifest["record_dp"]["shard"]
            self.assertEqual(store(), expected)
            extra = root / "extra.json"
            extra.write_text("{}")
            with self.assertRaisesRegex(ValueError, "two regular"):
                read_bundle(root, expected)
            extra.unlink()
            (root / "adapter.safetensors").write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_bundle(root, expected)
            manifest["record_dp"]["whole_plan_epsilon"] = 2.1
            changed = store()
            with self.assertRaisesRegex(ValueError, "manifest"):
                read_bundle(root, expected)
            with self.assertRaisesRegex(ValueError, "budget"):
                read_bundle(root, changed)

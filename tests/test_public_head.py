import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save

from fedllm.__main__ import check_federation, parse_args
from fedllm.data import DATASET_REVISION, MODEL_ID, load_public_calibration, read_client_records, synthetic_data
from fedllm.model import build_model
from fedllm.partition_audit import audit_partition
from fedllm.public_head import (
    HEAD_FILENAME,
    REPORT_FILENAME,
    head_weight,
    initialize_public_head,
    provenance,
)


class PublicHeadTests(unittest.TestCase):
    def test_calibration_length_defaults_to_training_length_and_can_be_pinned(self):
        command = ["fedllm", "--task", "cfpb", "--data-dir", "company", "--public-head", "head",
                   "--max-length", "512"]
        with patch("sys.argv", command):
            self.assertEqual(parse_args().public_head_max_length, 512)
        with patch("sys.argv", [*command, "--public-head-max-length", "256"]):
            args = parse_args()
        self.assertEqual((args.max_length, args.public_head_max_length), (512, 256))

    def test_federation_fingerprint_includes_the_audit_contents(self):
        model = torch.nn.Linear(1, 1)
        data = SimpleNamespace(benchmark={"seed": 42})
        args = SimpleNamespace(partition_audit="/site/audit.json", model=MODEL_ID)
        audit = {"shard_sha256": ["first", "second"]}
        with patch("fedllm.__main__.require_same_fingerprint") as fingerprint:
            check_federation(args, data, model, "head", audit)
            original = fingerprint.call_args.args[0]
            args.partition_audit = "/other-site/audit.json"
            check_federation(args, data, model, "head", audit)
            self.assertEqual(fingerprint.call_args.args[0], original)
            check_federation(args, data, model, "head", {"shard_sha256": ["first", "changed"]})
            self.assertNotEqual(fingerprint.call_args.args[0], original)

    def test_public_partition_audit_checks_the_training_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "public").mkdir()
            (root / "node-0").mkdir()
            records = b'{"text":"public example","label":0}\n'
            shard = root / "node-0/train.jsonl"
            shard.write_bytes(records)
            for split in ("calibration", "validation", "test"):
                (root / f"public/{split}.jsonl").write_bytes(records.replace(b"example", split.encode()))
            calibration = (root / "public/calibration.jsonl").read_bytes()
            (root / "public/benchmark.json").write_text(json.dumps({
                "dataset_revision": DATASET_REVISION, "nodes": 1, "seed": 42, "shard_sizes": [1], "alpha": 0.5,
                "label_names": ["intent"], "calibration_sha256": hashlib.sha256(calibration).hexdigest(),
                "calibration_records": 1, "validation_records": 1, "test_records": 1,
            }))
            digest = hashlib.sha256(records).hexdigest()
            audit = audit_partition(root)
            self.assertEqual(audit["shard_sha256"], [digest])
            read_client_records(root, 0, 1, "validation", partition_audit=audit)
            shard.write_bytes(records.replace(b"example", b"changed"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_client_records(root, 0, 1, "validation", partition_audit=audit)

    def test_calibration_opens_public_inputs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / "public"
            public.mkdir()
            calibration = b'{"text":"calibration","label":0}\n'
            digest = hashlib.sha256(calibration).hexdigest()
            (public / "calibration.jsonl").write_bytes(calibration)
            (public / "validation.jsonl").write_text('{"text":"validation","label":1}\n')
            benchmark = {
                "dataset_revision": DATASET_REVISION,
                "calibration_records": 1,
                "calibration_sha256": digest,
            }
            (public / "benchmark.json").write_text(json.dumps(benchmark))
            with patch("fedllm.data.encode_benchmark", side_effect=lambda *values, model_id: (*values, model_id)):
                fit, holdout, manifest, size, model_id = load_public_calibration(
                    root, 64, model_id="Qwen/Qwen2.5-1.5B-Instruct"
                )
            self.assertEqual(fit, [{"text": "calibration", "label": 0}])
            self.assertEqual(holdout, [{"text": "validation", "label": 1}])
            self.assertEqual(manifest, benchmark)
            self.assertEqual(size, 64)
            self.assertEqual(model_id, "Qwen/Qwen2.5-1.5B-Instruct")
            (public / "calibration.jsonl").write_bytes(calibration.replace(b"calibration", b"changed"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_public_calibration(root, 64)

    def test_public_head_loads_exact_weights_and_checks_provenance(self):
        data = synthetic_data(0, 42, 8)
        data.benchmark = {"dataset_revision": DATASET_REVISION, "calibration_sha256": "public-sha"}
        model = build_model("synthetic", data, torch.device("cpu"))
        target = head_weight(model)
        expected = torch.full_like(target, 0.125)
        payload = save({"weight": expected})
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / HEAD_FILENAME).write_bytes(payload)
            (root / REPORT_FILENAME).write_text(json.dumps({
                "provenance": provenance(data, 8),
                "head_sha256": digest,
            }))
            self.assertEqual(initialize_public_head(model, data, root, 8, freeze=True), digest)
            torch.testing.assert_close(target, expected, atol=0, rtol=0)
            self.assertFalse(target.requires_grad)
            self.assertTrue(any(parameter.requires_grad for parameter in model.parameters()))
            self.assertEqual(initialize_public_head(model, data, root, 8, head_only=True), digest)
            self.assertTrue(target.requires_grad)
            self.assertTrue(all(not param.requires_grad or param is target for param in model.parameters()))
            with self.assertRaisesRegex(ValueError, "provenance"):
                initialize_public_head(model, data, root, 16)
            (root / HEAD_FILENAME).write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                initialize_public_head(model, data, root, 8)


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save

from fedllm.data import DATASET_REVISION, load_public_calibration, synthetic_data
from fedllm.model import build_model
from fedllm.public_head import (
    HEAD_FILENAME,
    REPORT_FILENAME,
    head_weight,
    initialize_public_head,
    provenance,
)


class PublicHeadTests(unittest.TestCase):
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
            with patch("fedllm.data.encode_benchmark", side_effect=lambda *values: values):
                fit, holdout, manifest, size = load_public_calibration(root, 64)
            self.assertEqual(fit, [{"text": "calibration", "label": 0}])
            self.assertEqual(holdout, [{"text": "validation", "label": 1}])
            self.assertEqual(manifest, benchmark)
            self.assertEqual(size, 64)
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
            with self.assertRaisesRegex(ValueError, "provenance"):
                initialize_public_head(model, data, root, 16)
            (root / HEAD_FILENAME).write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                initialize_public_head(model, data, root, 8)


if __name__ == "__main__":
    unittest.main()

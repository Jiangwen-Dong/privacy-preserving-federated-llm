import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from fedllm.data import DATASET_REVISION, read_client_records
from fedllm.model import train_round
from fedllm.privacy import PrivacyLedger
from fedllm.verify import verify_run


class PrivacyTests(unittest.TestCase):
    def test_privacy_uses_replace_one_sensitivity_and_composes_steps(self):
        ledger = PrivacyLedger(500, 16, 0.75, 1.25, 1e-5)
        self.assertEqual(ledger.evidence()["sum_l2_sensitivity"], 1.5)
        self.assertEqual(ledger.noise_stddev, 1.875)
        one_step = ledger.epsilon_after(1)
        self.assertLess(one_step, ledger.epsilon_after(20))
        full_batch = PrivacyLedger(16, 16, 0.75, 1.25, 1e-5)
        rho = 1 / (2 * full_batch.noise_multiplier**2)
        self.assertLessEqual(full_batch.epsilon_after(1), rho + 2 * math.sqrt(rho * math.log(1e5)))

    def test_optimizer_receives_average_of_clipped_records_plus_calibrated_noise(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        inputs = torch.tensor([[10.0], [5.0]])
        train = TensorDataset(inputs, torch.ones_like(inputs), torch.zeros(2, dtype=torch.long))
        ledger = PrivacyLedger(2, 2, 1.0, 0.75, 1e-5)

        def logits(_model, ids, _mask, _device):
            return torch.cat((ids * parameter, torch.zeros_like(ids)), dim=1)

        with (
            patch("fedllm.model.logits", side_effect=logits),
            patch("fedllm.model.torch.randn", return_value=torch.ones_like(parameter)),
            patch.object(torch.optim.AdamW, "step"),
        ):
            train_round(
                torch.nn.Identity(), [parameter], train,
                SimpleNamespace(lr=0.01, local_steps=1, batch_size=2),
                torch.device("cpu"), random.SystemRandom(), torch.Generator(), ledger,
            )
        # Raw gradients are -5 and -2.5. Clip each to -1, add 1.5 and divide by 2.
        torch.testing.assert_close(parameter.grad, torch.tensor([-0.25]))
        self.assertEqual(ledger.steps, 1)

    def test_verifier_uses_maximum_and_rejects_inconsistent_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = []
            for node, size in enumerate((96, 128)):
                ledger = PrivacyLedger(size, 4, 1.0, 1.0, 1e-5)
                ledger.steps = 4
                reports.append({
                    "config": dict(node=node, world_size=2, task="synthetic", mode="ring",
                                   seed=42, rounds=2, local_steps=2, batch_size=4, clip=1.0,
                                   noise_multiplier=1.0, delta=1e-5, train_examples=size,
                                   no_dp=False, max_epsilon=None),
                    "rounds": [{"round": 1, "completed_private_steps": 2},
                               {"round": 2, "completed_private_steps": 4}],
                    "summary": dict(epsilon=ledger.epsilon_after(4), delta=ledger.delta,
                                    privacy=ledger.evidence()),
                })
            maximum = max(report["summary"]["epsilon"] for report in reports)
            for node, report in enumerate(reports):
                report["summary"]["max_epsilon"] = maximum
                path = root / f"node-{node}/metrics.json"
                path.parent.mkdir()
                path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(verify_run(root)["epsilon"], maximum)
            report["rounds"][0]["completed_private_steps"] = 1
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "step ledger"):
                verify_run(root)

    def test_client_loads_with_other_shard_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "public"
            public.mkdir()
            client = root / "node-1"
            client.mkdir()
            (public / "benchmark.json").write_text(
                json.dumps({"dataset_revision": DATASET_REVISION, "nodes": 2}), encoding="utf-8"
            )
            (public / "test.jsonl").write_text('{"text":"public test","label":1}\n', encoding="utf-8")
            (client / "train.jsonl").write_text('{"text":"local record","label":0}\n', encoding="utf-8")
            train, test, _ = read_client_records(root, rank=1, nodes=2)
            self.assertEqual(train, [{"text": "local record", "label": 0}])
            self.assertEqual(test, [{"text": "public test", "label": 1}])


if __name__ == "__main__":
    unittest.main()

import os
import unittest
from unittest.mock import patch

import torch

from fedllm.idle_run import check_devices
from fedllm.routing_robustness import SUPPORT_INTENTS, blended_state, support_subset, threshold_split


class DiagnosticTests(unittest.TestCase):
    def test_shared_a_and_nonuniform_b_weights(self):
        a = torch.arange(4).float()
        states = [{"q.lora_A.weight": a, "q.lora_B.weight": torch.tensor([i], dtype=torch.float32)}
                  for i in range(1, 4)]
        self.assertAlmostEqual(blended_state(states, [1, 0, 3])["q.lora_B.weight"].item(), 2.5)
        with self.assertRaises(ValueError):
            blended_state(states, [0, 0, 0])
        states[-1]["q.lora_A.weight"] = a + 1
        with self.assertRaises(ValueError):
            blended_state(states, [1, 1, 1])

    def test_coverage_threshold_split_uses_only_text_order_per_label(self):
        rows = [{"label": i % 3, "text": str(i)} for i in range(60)]
        mask = threshold_split(rows)
        self.assertEqual(int(mask.sum()), 30)
        self.assertTrue(torch.equal(mask, threshold_split(rows[::-1]).flip(0)))
        with self.assertRaises(ValueError):
            threshold_split(rows[:-1])

    def test_unknown_fallback_is_distinct_from_security_referral(self):
        names = list(SUPPORT_INTENTS) + ["other"]
        counts = support_subset(torch.tensor([0, 3, 1, 6, 6]), torch.tensor([0, 2, 7, 6, 5]), names)
        self.assertEqual(counts, dict(cases=3, others=2, correct=1, referred=2, false_referrals=1))

    def test_device_gate_never_accepts_physical_three_or_duplicate_ids(self):
        with patch("fedllm.idle_run.subprocess.check_output", return_value="0, GPU-a\n3, GPU-b\n7, GPU-c\n"):
            for ids in ("GPU-c,GPU-b", "GPU-a,GPU-a", "0,7", "GPU-unknown,GPU-c"):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=ids), self.assertRaises(ValueError):
                    check_devices(2)
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-a,GPU-c"):
                self.assertEqual(check_devices(2), ["GPU-a", "GPU-c"])

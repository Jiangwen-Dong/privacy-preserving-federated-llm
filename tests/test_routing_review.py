import unittest

import torch

from fedllm.routing_review import guardrails, review_curve
from fedllm.routing_robustness import SUPPORT_INTENTS


class SelectiveTests(unittest.TestCase):
    def test_calibration_remains_blind_to_truth_evaluation_and_unrelated_inputs(self):
        scores = torch.tensor([-1., -1., -2., -3., -7., -1., -1., -1., -1., -2.])
        fit = torch.arange(10) < 5
        correct = torch.tensor([False, True] * 5)
        outside = torch.tensor([-.5, -1.5, -2.5])
        original = review_curve(scores, fit, correct, outside)
        changed = scores.clone()
        changed[~fit] = 20.
        other = review_curve(changed, fit, ~correct, outside * 10.)
        self.assertEqual([v["threshold"] for v in original.values()], [v["threshold"] for v in other.values()])
        check = original["20"]
        self.assertEqual(check["unrelated_accepted"], 1)
        self.assertEqual(check["calibration_accepted"], 2)
        self.assertEqual(check["online"], dict(count=5, accepted=4, correct=2, wrong=2))
        self.assertEqual(check["fixed_count"], dict(count=5, accepted=1, correct=1, wrong=0))
        with self.assertRaises(ValueError):
            review_curve(scores, torch.ones_like(fit), correct, outside)

    def test_extra_review_counts_missed_support_and_ordinary_work_separately(self):
        names = [*SUPPORT_INTENTS, "ordinary", "other"]
        truth = torch.tensor([0, 1, 0, 6, 7])
        first = torch.tensor([0, 6, 6, 6, 6])
        second = torch.tensor([6, 2, 7, 1, 7])
        selected = torch.tensor([True, True, True, True, False])
        measures = guardrails(names, truth, first, second, selected)
        self.assertEqual([x["support_to_ordinary"] for x in measures.values()], [2, 2, 1])
        self.assertEqual([x["ordinary_reviewed"] for x in measures.values()], [1, 1, 2])
        self.assertEqual([x["support_reviewed"] for x in measures.values()], [0, 1, 2])
        self.assertEqual(measures["either"]["overall"]["accepted"], 1)
        with self.assertRaises(ValueError):
            guardrails(names, truth, first, first, selected)

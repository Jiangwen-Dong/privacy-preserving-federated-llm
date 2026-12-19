import math
import unittest

import torch

from check_inference_stability import differences, max_error


class StabilityTests(unittest.TestCase):
    def test_changes_include_two_different_errors(self):
        truth = torch.tensor([0, 1, 1, 2])
        before = torch.tensor([0, 3, 0, 2])
        after = torch.tensor([3, 1, 3, 2])
        self.assertEqual(differences(before, after, truth), dict(changed=3, examples=4, lost=1, gained=1))
        with self.assertRaises(ValueError):
            differences(before, after.unsqueeze(1), truth)

    def test_no_broadcast_or_invalid_state(self):
        stored = {"first": torch.zeros(2), "second": torch.zeros(2, 1)}
        candidate = {**stored, "first": torch.tensor([.01, -.25])}
        self.assertEqual(max_error(stored, candidate), .25)
        for invalid in (torch.zeros(1), torch.zeros(2).double(), torch.tensor([math.nan, 1.])):
            with self.assertRaises(ValueError):
                max_error(stored, {**stored, "first": invalid})
        with self.assertRaises(ValueError):
            max_error(stored, {"first": stored["first"]})

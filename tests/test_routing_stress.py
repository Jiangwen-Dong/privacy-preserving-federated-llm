import unittest

import torch

from fedllm.routing_stress import CORRESPONDENCES, outcome, paired, transfer, transpose


class StressTests(unittest.TestCase):
    def test_typo_is_deterministic_and_preserves_boundary_characters(self):
        text = "PIN 1234 please!"
        altered = transpose(text)
        self.assertEqual(altered, transpose(text))
        self.assertEqual(len(altered), len(text))
        self.assertEqual(sorted(altered), sorted(text))
        self.assertTrue(altered.startswith("PIN 1234 p"))
        self.assertTrue(altered.endswith("e!"))
        changed = [i for i, (a, b) in enumerate(zip(altered, text, strict=True)) if a != b]
        self.assertEqual(len(changed), 2)
        self.assertEqual(changed[1] - changed[0], 1)
        self.assertEqual(transpose("my PIN 5555 AAAA"), "my PIN 5555 AAAA")

    def test_transfer_direction_and_irrelevant_exclusion(self):
        a = [*CORRESPONDENCES, "other"]
        b = ["another", *reversed(CORRESPONDENCES.values())]
        for task, source, target in (("clinc150", a, b), ("banking77", b, a)):
            examples = [{"label": i, "text": label} for i, label in enumerate(source)]
            mapped = transfer(task, examples, source, target)
            self.assertEqual(len(mapped), 4)
            pairs = [(r["text"], target[r["label"]]) for r in mapped]
            actual = dict(pairs) if task == "clinc150" else {v: k for k, v in pairs}
            self.assertEqual(actual, CORRESPONDENCES)

    def test_coverage_and_accuracy_have_separate_denominators(self):
        labels = torch.tensor([0, 1, 2, 3])
        clean = torch.tensor([0, 1, 3, 3])
        altered = torch.tensor([1, 2, 2, 3])
        score = outcome(clean, torch.tensor([.75, .5, .9, .1]), labels, .75)
        self.assertEqual(score, dict(count=4, forced_correct=3, accepted=2, accepted_correct=1, accepted_wrong=1))
        self.assertEqual(paired(clean, altered, labels), dict(flipped=3, lost_correct=2, gained_correct=1))

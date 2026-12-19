import unittest
from statistics import mean

import numpy as np
import torch

from fedllm.causal import routing_scores
from fedllm.distill_analysis import compare, sample_measures, site_measures


class MatchedSiteTests(unittest.TestCase):
    def test_minimum_site_is_reselected_within_each_release(self):
        scores = np.zeros((1, 3, 3, 4))
        scores[0, :, :, -1] = [[.8, .5, .7], [.2, .8, .4], [.7, .4, .1]]
        self.assertEqual(site_measures(scores)[0, :, -1].tolist(), [.5, .2, .1])
        with self.assertRaises(ValueError):
            site_measures(scores[:, :, :2])

    def test_scores_match_confusion_tables_and_identical_methods_pair_exactly(self):
        rng = np.random.default_rng(951)
        labels = np.array([0]*5 + [2]*5 + [1]*5)
        counts = np.array([[10, 3, 9], [4, 3, 1], [0, 15, 2]])
        prediction = rng.integers(4, size=(3, 3, len(labels)))
        values = sample_measures(labels, {"both": prediction, "down": prediction}, counts, draws=52)
        self.assertTrue(np.array_equal(values["both"], values["down"]))
        result = compare(values)
        for contrast in result["contrasts"]["both minus down"].values():
            self.assertEqual(contrast, {"points": 0., "lower": 0., "upper": 0.})
        def score(run, site, weights=None):
            return routing_scores(torch.tensor(labels), torch.tensor(prediction[run, site]), 3, weights)
        for metric in ("macro_f1", "accuracy", "validity"):
            expected = mean(score(r, s)[metric] for r in range(3) for s in range(3))
            self.assertAlmostEqual(expected, result["means"]["both"][metric])
        worst = mean(min(score(r, s, counts[s])["macro_f1"] for s in range(3)) for r in range(3))
        self.assertAlmostEqual(worst, result["means"]["both"]["weakest"])
        shared = sample_measures(labels, {"start": prediction[:, :1]}, counts, draws=5)
        worst = mean(min(score(r, 0, counts[s])["macro_f1"] for s in range(3)) for r in range(3))
        self.assertAlmostEqual(worst, shared["start"][0, -1])

    def test_mismatched_repeats_are_rejected(self):
        with self.assertRaises(ValueError):
            sample_measures(np.array([0, 1]), {"start": np.zeros((2, 3, 2))}, np.ones((3, 2)), draws=3)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import torch

from fedllm.routing_analysis import METRICS, bootstrap, resampled_scores, stratified_indices
from fedllm.routing_eval import score_predictions


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([2, 2, 1, 0, 0, 0])
        self.predicted = np.array([1, 3, 1, 0, 1, 0])
        self.weights = np.array([[2, 1, 3], [0, 1, 6], [1, 3, 0]])

    def test_fast_scores_equal_explicit_confusions_with_misses_and_absent_classes(self):
        indices = stratified_indices(self.labels, 3, np.random.default_rng(42), 16)
        values = resampled_scores(self.labels, self.predicted, indices, self.weights)
        audit = {"label_counts": self.weights.tolist()}
        for chosen, scores in zip(indices, values, strict=True):
            np.testing.assert_array_equal(np.bincount(self.labels[chosen]), np.bincount(self.labels))
            result = score_predictions(torch.tensor(self.labels[chosen]), torch.tensor(self.predicted[chosen]),
                                       audit, audit)
            np.testing.assert_allclose([result[k] for k in METRICS], scores, atol=1e-9)

    def test_shared_bootstrap_keeps_identical_predictions_paired(self):
        inputs = {"one": [self.predicted], "two": [self.predicted] * 3,
                  "three": [self.predicted, self.labels, self.predicted]}
        draws = bootstrap(self.labels, inputs, self.weights, draws=100)
        np.testing.assert_allclose(draws["one"], draws["two"])
        self.assertTrue((draws["three"][:, 1] >= draws["one"][:, 1] - 1e-8).all())
        self.assertGreater(draws["three"][:, 1].mean(), draws["one"][:, 1].mean())

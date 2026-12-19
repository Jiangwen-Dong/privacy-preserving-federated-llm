import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fedllm.routing_analysis import METRICS, bootstrap, resampled_scores, stratified_indices, timings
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

    def test_sensitivity_resamples_arms_but_pairs_decoders_and_validation_rows(self):
        common = [self.predicted, self.labels, self.labels]
        vectors = {"a/raw": common, "a/beam4": common, "b/raw": common, "public/raw": [self.predicted]}
        paired = bootstrap(self.labels, vectors, self.weights, draws=100)
        changed = bootstrap(self.labels, vectors, self.weights, draws=100, independent_repeats=True)
        np.testing.assert_allclose(paired["a/raw"], paired["b/raw"])
        np.testing.assert_allclose(changed["a/raw"], changed["a/beam4"])
        np.testing.assert_allclose(changed["public/raw"], paired["public/raw"])
        self.assertFalse(np.array_equal(changed["a/raw"], changed["b/raw"]))

    def test_timing_uses_max_rank_in_each_round_and_checks_consistency(self):
        trial = {"sizes": [200, 300], "rounds": 2}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            status = {"seconds_including_queue": 30., "exit_code": 0}
            (root / "training-exit.json").write_text(json.dumps(status))
            for rank in range(2):
                site = root / f"node-{rank}"
                site.mkdir()
                rounds = [dict(train_s=2.+int(rank == r), aggregation_s=.2, round_s=2.2+int(rank == r))
                          for r in range(2)]
                (site / "metrics.json").write_text(json.dumps({"rounds": rounds}))
            self.assertEqual(timings(root, trial)["max_rank_round_s"], [3.2, 3.2])
            rounds[0]["train_s"] += 1.
            (site / "metrics.json").write_text(json.dumps({"rounds": rounds}))
            with self.assertRaises(ValueError):
                timings(root, trial)

import unittest

import numpy as np

from fedllm.cfpb_blocks import calendar_weights, paired_block_intervals


def switching_company_fixture(days):
    # Both arms see the same three true labels at each company on every date.
    good = np.eye(3, dtype=np.int64) * 8
    wrong = np.roll(good, 1, axis=1)
    data = np.tile(good, (2, days, 3, 1, 1))
    for day in range(days):
        data[0, day, day % 2] = wrong
        data[1, day, 1 - day % 2] = wrong
    return data


class CalendarBlockTests(unittest.TestCase):
    def test_circular_blocks_stay_in_each_stratum_and_truncate_last_block(self):
        class Starts:
            def integers(self, high, size):
                return np.full(size, high - 1)

        weights = calendar_weights(Starts(), 2, (5, 4), 3)
        np.testing.assert_array_equal(weights, [[2, 1, 0, 0, 2, 1, 1, 0, 2]] * 2)

    def test_worst_company_is_recomputed_for_each_arm_and_draw(self):
        data = switching_company_fixture(17)
        results = paired_block_intervals(data, (9, 8), block_days=3, draws=100, seed=8)
        # The arms exchange company identities. Every draw has exactly equal worst-company F1,
        # even though each named company's interval for the difference is nondegenerate.
        worst = results["worst_company_macro_f1"]
        self.assertLess(worst["scores"][0], 0.5)
        self.assertEqual(worst["difference_ci95_points"], [0., 0.])
        lower, upper = results["company_0_macro_f1"]["difference_ci95_points"]
        self.assertLess(lower, upper)
        self.assertEqual(results["pooled_macro_f1"]["scores"], [2/3, 2/3])

    def test_perfect_and_always_wrong_give_known_effect_on_all_endpoints(self):
        data = np.tile(np.eye(3, dtype=np.int64), (2, 65, 3, 1, 1))
        data[1] = np.roll(data[1], 1, axis=-1)
        for length in (7, 14, 28):
            results = paired_block_intervals(data, (33, 32), block_days=length, draws=131)
            for values in results.values():
                self.assertEqual(values["difference_ci95_points"], [100., 100.])
                self.assertEqual(values["score_ci95"], [[1., 1.], [0., 0.]])

    def test_support_and_calendar_mismatches_fail_closed(self):
        data = switching_company_fixture(20)
        with self.assertRaisesRegex(ValueError, "strata"):
            paired_block_intervals(data, (10, 9))
        data[1, 0, 1, 1, 2] += 1
        with self.assertRaisesRegex(ValueError, "identical"):
            paired_block_intervals(data, (10, 10))

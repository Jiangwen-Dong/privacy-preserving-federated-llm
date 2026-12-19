import copy
import random
import unittest
from itertools import product

from fedllm.capacity import POLICIES, offline_bound, schedule, verify
from fedllm.schedule_replay import replay, synthetic_traces


class CapacityTests(unittest.TestCase):
    def test_legacy_placements_and_changed_prediction(self):
        jobs, traces = synthetic_traces()
        for actual in traces.values():
            upper = offline_bound(jobs, actual)
            for policy in POLICIES:
                result = schedule(jobs, actual, traces["balanced"], policy)
                verify(jobs, actual, result)
                self.assertLessEqual(result["completed"], upper)
                if policy in ("fixed", "compute_only"):
                    self.assertEqual(result, replay(jobs, actual, policy))

    def test_rank_by_future_availability_never_relax_observed_limit(self):
        jobs = [{"name": name, "rounds": 1, "release_window": 0, "demand": [[1, 1, x]]}
                for name, x in (("light", 1), ("large", 2))]
        windows = [[[1, 1, 2]], [[1, 1, 1]]]
        self.assertEqual(schedule(jobs, windows, windows)["completed"], 2)
        self.assertEqual(schedule(jobs, windows, windows, "no_network")["completed"], 1)
        for p in POLICIES:
            failed_forecast = schedule(jobs, windows[::-1], windows, p)
            self.assertEqual(failed_forecast["placements"][0]["job"], "light")
            verify(jobs, windows[::-1], failed_forecast)

    def test_no_future_actual_peeking(self):
        jobs, traces = synthetic_traces()
        first, second = traces["balanced"], traces["limited_checkpoint"]
        actual = first[:3] + second[3:]
        for policy in POLICIES:
            early = lambda x: [p for p in schedule(jobs, x, first, policy)["placements"] if p["window"] < 3]
            self.assertEqual(early(first), early(actual))

    def test_verify_refuses_reuse_wrong_quota_and_missing_work(self):
        jobs, traces = synthetic_traces()
        trace = traces["balanced"]
        out = schedule(jobs, trace, trace)
        for field, value in (("round", 2), ("job", "absent"), ("window", -1)):
            altered = copy.deepcopy(out)
            altered["placements"][0][field] = value
            with self.assertRaises(ValueError):
                verify(jobs, trace, altered)
        for trace2 in ([[[0, 0, 0]] * 3] * 8, [[[0, 10, 100]] * 2] * 8):
            with self.assertRaises(ValueError):
                verify(jobs, trace2, out)
        with self.assertRaises(ValueError):
            verify(jobs, trace, {**out, "completed": 999})
        with self.assertRaises(ValueError):
            schedule(jobs + jobs, trace, trace)
        with self.assertRaises(ValueError):
            schedule(jobs, trace, trace, "unknown")

    def test_exact_hindsight_limit_matches_brute_force(self):
        rng = random.Random(44)
        for _ in range(20):
            jobs = [{"name": str(i), "demand": [[rng.randrange(1, 4), 1, 1]], "rounds": rng.randint(1, 2),
                     "release_window": rng.randrange(2)} for i in range(3)]
            capacities = [[[rng.randrange(1, 7), 3, 3]] for _ in range(3)]
            best = 0
            for bits in product((0, 1), repeat=9):
                if any(sum(bits[w*3+i]*job["demand"][0][0] for i, job in enumerate(jobs)) > capacities[w][0][0]
                       for w in range(3)):
                    continue
                n = sum(sum(bits[w*3+i] for w in range(job["release_window"], 3)) >= job["rounds"]
                        for i, job in enumerate(jobs))
                best = max(n, best)
            self.assertEqual(offline_bound(jobs, capacities), best)


if __name__ == "__main__":
    unittest.main()

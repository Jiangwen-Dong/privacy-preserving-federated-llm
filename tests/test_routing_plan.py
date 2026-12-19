import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fedllm.data import manifest_digest
from fedllm.privacy import training_epsilon
from fedllm.release_journal import ACCOUNTANT_VERSION
from fedllm.routing_campaign import run_slot
from fedllm.routing_audit import curve, envelope
from fedllm.routing_data import write_json
from fedllm.routing_plan import (DELTA, check_plan_sources, check_rollout_batches, composition, open_plan,
                                 schedule, settings)
from fedllm.routing_train import objective_at


class RoutingPlanTests(unittest.TestCase):
    def test_rollout_batch_is_public_and_consistent(self):
        policy = dict(settings("rloo"), rollout_prompts=32)
        check_rollout_batches([policy, dict(settings("hybrid"), rollout_prompts=32), settings("sft")])
        for invalid in (settings("rloo"), dict(settings("hybrid"), rollout_prompts=16),
                        dict(settings("sft"), rollout_prompts=32), dict(policy, rollout_prompts=129),
                        dict(policy, rollout_prompts=True)):
            with self.assertRaises(ValueError):
                check_rollout_batches([policy, invalid])

    def test_fixed_matrix_with_matched_work_and_hybrid_budget(self):
        slots = list(schedule())
        self.assertEqual(len(set(slots)), 64)
        for task, arm, seed in slots:
            trial = settings(arm)
            nodes = 6 if trial["kind"] == "six" else 3
            self.assertEqual(nodes * trial["batch_size"] * trial["rounds"] * trial["local_steps"], 4608)
            if arm == "hybrid":
                self.assertEqual([objective_at(trial, i) for i in range(1, 5)], ["sft", "sft", "rloo", "rloo"])

    def test_overlap_composes_instead_of_resetting_or_adding_site_maxima(self):
        trial = dict(settings("sft"), sizes=[3000, 2500, 2700], noise_multiplier=4.)
        duplicate = dict(trial, sizes=list(reversed(trial["sizes"])))
        expected = training_epsilon(2500, 128, 4., 24, DELTA)
        self.assertAlmostEqual(composition([trial, duplicate]), expected)
        self.assertLess(composition([trial]), expected)
        self.assertGreater(composition([trial, dict(duplicate, noise_multiplier=2.)]), expected)
        with self.assertRaises(ValueError):
            composition([dict(trial, noise_multiplier=0.)])

    def test_orderwise_envelope_matches_separate_worst_case_calculation(self):
        first = dict(settings("sft"), sizes=[3100, 2500, 3000], noise_multiplier=3.)
        second = dict(first, batch_size=64, sizes=[1210, 1580, 1700], noise_multiplier=4.)
        groups = [[curve(n, t["batch_size"], t["noise_multiplier"], 12) for n in t["sizes"]]
                  for t in (first, second)]
        self.assertAlmostEqual(envelope(groups)["epsilon"], composition([first, second]))

    def test_refuse_altered_plan_or_claimed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = dict(settings("sft"), sizes=[3000, 2500, 2700], noise_multiplier=4., run_id="abc")
            plan = {"cap": 2., "delta": DELTA, "accountant_version": ACCOUNTANT_VERSION,
                    "trials": [trial], "planned_epsilon": composition([trial])}
            write_json(root / "plan.json", plan)
            (root / "plan.sha256").write_text(manifest_digest(plan))
            self.assertEqual(plan, open_plan(root))
            changed = json.loads(json.dumps(plan))
            changed["trials"][0]["noise_multiplier"] = .2
            write_json(root / "plan.json", changed)
            with self.assertRaises(ValueError):
                open_plan(root)
            args = SimpleNamespace(campaign=root, data=root, warm=root)
            (root / "abc").mkdir()
            with patch("fedllm.routing_campaign.launch") as launch, self.assertRaises(RuntimeError):
                run_slot(args, trial, manifest_digest(plan))
            launch.assert_not_called()

    def test_rebuild_rejects_a_changed_arm_even_if_outer_checksum_was_replaced(self):
        plan = {"trials": [dict(settings("rloo"), rollout_prompts=32)]}
        with patch("fedllm.routing_plan.build_plan", return_value=plan) as build:
            check_plan_sources(plan, "data", "warm")
            build.assert_called_once_with("data", "warm", rollout_prompts=32)
            altered = json.loads(json.dumps(plan))
            altered["trials"][0]["lr"] = 1.
            with self.assertRaisesRegex(ValueError, "schedule"):
                check_plan_sources(altered, "data", "warm")

    def test_reentry_checks_evidence_and_predictions_without_a_send(self):
        with tempfile.TemporaryDirectory() as folder, patch("fedllm.routing_campaign.launch") as launch:
            root = Path(folder)
            slot = root / "abc"
            slot.mkdir()
            (root / "banking77" / "reference").mkdir(parents=True)
            write_json(root / "banking77/reference/audit.json", {})
            trial = dict(settings("sft"), task="banking77", run_id="abc", partition_audit_sha256=manifest_digest({}))
            args = SimpleNamespace(campaign=root, data=root, warm=root)
            predictions = {"prediction_sha256": manifest_digest([4])}
            report = {"trial": trial, "campaign_sha256": "test", "status": "verified", "adapter_sha256": "a",
                      "scores": {"raw": predictions, "constrained": predictions}}
            write_json(slot / "verified.json", report)
            write_json(slot / "training-exit.json", {"exit_code": 1})
            with self.assertRaisesRegex(ValueError, "existing receipt"):
                run_slot(args, trial, "test")
            write_json(slot / "training-exit.json", {"exit_code": 0})
            for mode in ("raw", "constrained"):
                write_json(slot / f"{mode}.json", [4])
            with patch("fedllm.routing_campaign.verify_evidence", return_value=({"adapter_sha256": "a"}, predictions)):
                run_slot(args, trial, "test")
                write_json(slot / "constrained.json", [3])
                with self.assertRaisesRegex(ValueError, "validation"):
                    run_slot(args, trial, "test")
            with patch("fedllm.routing_campaign.verify_evidence", return_value=({"adapter_sha256": "b"}, predictions)):
                with self.assertRaisesRegex(ValueError, "saved release"):
                    run_slot(args, trial, "test")
            launch.assert_not_called()

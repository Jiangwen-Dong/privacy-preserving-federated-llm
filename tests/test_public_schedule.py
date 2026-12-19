import tempfile
import unittest
from pathlib import Path

from check_public_schedule import allowed_files, streams, validate_files, verified_recipe
from fedllm.data import manifest_digest
from fedllm.routing_plan import REFERENCE_AUDITS, settings


class PublicScheduleTests(unittest.TestCase):
    def test_repeatable_and_distinct_public_streams(self):
        seen = set()
        fingerprints = set()
        for task, count in [("banking77", 770), ("clinc150", 1500)]:
            for repeat in (42, 43, 44):
                for rank in range(3):
                    s = streams(task, repeat, rank, count)
                    self.assertEqual(s, streams(task, repeat, rank, count))
                    batches, noise, policy = s
                    self.assertEqual(len(batches), 12)
                    self.assertEqual(len({tuple(b) for b in batches}), 12)
                    self.assertTrue(all(len(b) == len(set(b)) == 128 and 0 <= min(b) <= max(b) < count
                                        for b in batches))
                    fingerprints.add(manifest_digest(batches))
                    seen.update((noise, policy))
        self.assertEqual((len(seen), len(fingerprints)), (36, 18))
        with self.assertRaises(ValueError):
            streams("clinc150", 42, 3, 1500)

    def test_public_inputs_exclude_private_and_test_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for key in allowed_files():
                file = root / key
                file.parent.mkdir(exist_ok=True, parents=True)
                file.touch()
            validate_files(root)
            for name in ("train.jsonl", "test.jsonl", "local.safetensors", "release.sqlite3"):
                (root / name).touch()
                with self.assertRaises(ValueError):
                    validate_files(root)
                (root / name).unlink()
            (root / "extra").symlink_to(root / "campaign")
            with self.assertRaises(ValueError):
                validate_files(root)

    def test_only_the_reference_step_configuration_is_allowed(self):
        for objective in ("sft", "rloo"):
            trial = dict(settings(objective), task="banking77", arm=objective, seed=42,
                         run_id=f"banking77-{objective}-42", warm="banking77-0.5B",
                         partition_audit_sha256=REFERENCE_AUDITS["banking77"], sizes=[2921, 3044, 2487],
                         noise_multiplier=6.3)
            for condition, expected in (("noise", 6.3), ("clip", 0.)):
                args = ("banking77", 42, objective, condition)
                self.assertEqual(verified_recipe(trial, *args), expected)
                for k, v in (("clip", 0.), ("rollout_prompts", 32), ("batch_size", 64), ("rounds", 1),
                             ("noise_multiplier", float("nan")), ("partition_audit_sha256", "wrong")):
                    with self.assertRaises(ValueError):
                        verified_recipe({**trial, k: v}, *args)

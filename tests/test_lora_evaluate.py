import json
import tempfile
import unittest
from pathlib import Path

import torch
from peft import get_peft_model_state_dict

from fedllm.data import manifest_digest, synthetic_data
from fedllm.lora_evaluate import (
    checkpoint_tensors, install_tensors, load_replay_audit, mean_effective_tensors, mean_tensors,
    replay_label_counts, site_macro_f1,
)
from fedllm.model import build_model
from fedllm.public_head import head_weight


class LoraEvaluateTests(unittest.TestCase):
    def test_replay_requires_the_training_audit_and_accepts_legacy_reports(self):
        audit = {"partition_seed": 42, "label_counts": [[3, 1], [1, 3]]}
        report = {"config": {"partition_audit_sha256": manifest_digest(audit)}}
        legacy = {"config": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(dict(reversed(list(audit.items()))), indent=4))
            self.assertEqual(load_replay_audit(path, [report, report]), audit)
            self.assertEqual(load_replay_audit(path, [legacy]), audit)
            self.assertIsNone(load_replay_audit(None, [legacy]))
            with self.assertRaisesRegex(ValueError, "same partition audit"):
                load_replay_audit(None, [report])
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_replay_audit(path, [legacy, report])
            path.write_text(json.dumps({**audit, "label_counts": [[2, 2], [1, 3]]}))
            with self.assertRaisesRegex(ValueError, "same partition audit"):
                load_replay_audit(path, [report])

    def test_standalone_replay_selects_the_trained_shard(self):
        audit = {"label_counts": [[4, 1], [2, 3], [1, 4]]}
        benchmark = {"shard_sizes": [5, 5, 5], "label_names": ["first", "second"]}
        report = {"config": {"node": 0, "shard_id": 2}}
        self.assertEqual(replay_label_counts(audit, benchmark, [report]).tolist(), [[1, 4]])
        legacy = [{"config": {"node": rank}} for rank in range(3)]
        self.assertEqual(replay_label_counts(audit, benchmark, legacy).tolist(), audit["label_counts"])
        with self.assertRaisesRegex(ValueError, "distinct benchmark shards"):
            replay_label_counts(audit, benchmark, [report, report])

    def test_one_time_average_reloads_the_saved_trainable_tensors(self):
        model = build_model("synthetic", synthetic_data(0, 42, 8), torch.device("cpu"))
        expected = {key: value.clone() for key, value in get_peft_model_state_dict(model).items()}
        trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "node-0"
            second = Path(directory) / "node-1"
            model.save_pretrained(first / "adapter", save_embedding_layers=False)
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.requires_grad:
                        parameter.add_(0.25)
            model.save_pretrained(second / "adapter", save_embedding_layers=False)
            average = mean_tensors([
                checkpoint_tensors(path, expected, trainable_count) for path in (first, second)
            ])
        install_tensors(model, average)
        for key, weight in get_peft_model_state_dict(model).items():
            torch.testing.assert_close(weight, expected[key] + 0.125)

    def test_site_macro_f1_reweights_label_rows(self):
        confusion = torch.tensor([[8, 2], [4, 6]])
        observed = site_macro_f1(confusion, torch.tensor([6, 2]))
        self.assertAlmostEqual(observed, (9.6 / 11.6 + 2.4 / 4.4) / 2)

    def test_rank_setting_keeps_scale_and_classifier_shape(self):
        device = torch.device("cpu")
        data = synthetic_data(0, 42, 8)
        reference = build_model("synthetic", data, device)
        smaller = build_model("synthetic", data, device, lora_rank=4)
        self.assertEqual(reference.peft_config["default"].lora_alpha, 16)
        self.assertEqual(smaller.peft_config["default"].r, 4)
        self.assertEqual(smaller.peft_config["default"].lora_alpha, 8)
        self.assertEqual(head_weight(reference).shape, head_weight(smaller).shape)

    def test_effective_mean_matches_dense_rank_projection_and_averages_head(self):
        generator = torch.Generator().manual_seed(15)
        a = "proj.lora_A.weight"
        b = "proj.lora_B.weight"
        checkpoints = [
            {a: torch.randn(2, 5, generator=generator), b: torch.randn(4, 2, generator=generator),
             "score.weight": torch.full((3, 4), float(i))}
            for i in range(3)
        ]
        mean = torch.stack([state[b] @ state[a] for state in checkpoints]).mean(dim=0)
        u, singular, vh = torch.linalg.svd(mean, full_matrices=False)
        averaged, error = mean_effective_tensors(checkpoints)
        torch.testing.assert_close(averaged[b] @ averaged[a], (u[:, :2] * singular[:2]) @ vh[:2])
        torch.testing.assert_close(averaged["score.weight"], torch.ones(3, 4))
        self.assertAlmostEqual(error, (singular[2:].norm() / singular.norm()).item(), places=6)


if __name__ == "__main__":
    unittest.main()

import unittest

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

from fedllm.data import synthetic_data
from fedllm.head_features import extract_features
from fedllm.model import build_model, logits
from fedllm.public_head import head_weight
from fedllm.residual_head import clipped_gradient_sum


class ResidualHeadTests(unittest.TestCase):
    def test_clipped_sum_matches_per_record_autograd(self):
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(9, 5, generator=generator, dtype=torch.float64)
        features[0].zero_()
        starting_logits = torch.randn(9, 3, generator=generator, dtype=torch.float64)
        weight = torch.randn(3, 5, generator=generator, dtype=torch.float64, requires_grad=True)
        labels = torch.arange(9) % 3
        clip = 0.4
        expected = torch.zeros_like(weight)
        for x, offset, label in zip(features, starting_logits, labels):
            loss = F.cross_entropy((offset + weight @ x).unsqueeze(0), label.unsqueeze(0))
            gradient, = torch.autograd.grad(loss, weight)
            expected += gradient * min(1.0, clip / max(gradient.norm().item(), 1e-12))
        actual = clipped_gradient_sum(features, starting_logits, labels, weight, clip)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_replace_one_changes_clipped_sum_by_at_most_twice_clip(self):
        generator = torch.Generator().manual_seed(11)
        features = torch.randn(8, 6, generator=generator)
        offsets = torch.randn(8, 4, generator=generator)
        labels = torch.arange(8) % 4
        head = torch.zeros(4, 6)
        clip = 0.25
        before = clipped_gradient_sum(features, offsets, labels, head, clip)
        features[3] *= -10
        offsets[3] *= 3
        labels[3] = (labels[3] + 1) % 4
        after = clipped_gradient_sum(features, offsets, labels, head, clip)
        self.assertLessEqual((before - after).norm().item(), 2 * clip + 1e-6)

    def test_diagonal_clipping_matches_autograd(self):
        generator = torch.Generator().manual_seed(13)
        features = torch.rand(7, 4, generator=generator, dtype=torch.float64)
        offsets = torch.randn(7, 4, generator=generator, dtype=torch.float64)
        labels = torch.arange(7) % 4
        weight = torch.randn(4, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        clip = 0.35
        expected = torch.zeros_like(weight)
        for x, offset, label in zip(features, offsets, labels):
            score = offset + weight[:, 0] * x + weight[:, 1]
            loss = F.cross_entropy(score.unsqueeze(0), label.unsqueeze(0))
            gradient, = torch.autograd.grad(loss, weight)
            expected += gradient * min(1.0, clip / gradient.norm().item())
        actual = clipped_gradient_sum(features, offsets, labels, weight, clip, diagonal=True)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_cached_token_features_align_with_qwen_classifier_pooling(self):
        device = torch.device("cpu")
        data = synthetic_data(0, 42, 8)
        model = build_model("synthetic", data, device).eval()
        ids = torch.tensor([[0, 1, 2, 0], [3, 0, 4, 0]])
        mask = ids.ne(0).long()
        labels = torch.tensor([0, 1])
        cache = extract_features(model, TensorDataset(ids, mask, labels), device, 1)
        with torch.no_grad():
            reference = logits(model, ids, mask, device)
            reconstructed = F.linear(cache["features"], head_weight(model))
        torch.testing.assert_close(cache["logits"], reference)
        torch.testing.assert_close(reconstructed, reference)
        torch.testing.assert_close(cache["labels"], labels)


if __name__ == "__main__":
    unittest.main()

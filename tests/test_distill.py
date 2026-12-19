import unittest
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from fedllm.distill import ENTRY, HEADER, Replies, ReplyRound, consensus, fit_public, targets
from fedllm.routing_distill import public_anchors
from fedllm.routing_stress import transpose


class PublicTeachingTests(unittest.TestCase):
    def setUp(self):
        self.first = Replies(torch.tensor([[0, 1], [3, 2]]), torch.tensor([.75, .5]))
        self.other = Replies(torch.tensor([[2, 1], [2, 1]]), torch.tensor([.5, .5]))
        self.args = [["p1", "p2"], list("abcd"), "release42", "up", 2]
        self.stage = ReplyRound.for_public(*self.args)
        self.messages = [(i, self.stage.encode(i, r)) for i, r in enumerate((self.first, self.other))]
        self.refs = {i: sha256(b).hexdigest() for i, b in self.messages}

    def test_binary_round_trip_and_order(self):
        batch = self.stage.receive(self.messages[::-1], self.refs)
        for i, original in enumerate((self.first, self.other)):
            self.assertTrue(torch.equal(original.first_weight, batch[i].first_weight))
            self.assertTrue(torch.equal(original.labels, batch[i].labels))
            self.assertEqual(len(self.messages[i][1]), HEADER.size + ENTRY.size * 2)
        self.assertEqual(ENTRY.size, 8)

    def test_wrong_public_prompt_order_schema_stage_and_duplicate(self):
        for k, replacement in enumerate((["p2", "p1"], list("abdc"), "release43", "down", 3)):
            altered = self.args.copy()
            altered[k] = replacement
            with self.assertRaises(ValueError):
                ReplyRound.for_public(*altered).receive(self.messages, self.refs)
        a, b = self.messages
        for invalid in ([a], [a, b, b], [(0, b[1]), (1, a[1])], [(0, a[1][:-1]), b],
                        [(0, a[1][:-1] + b"X"), b], [(0, a[1]+b"0"), b]):
            with self.assertRaises(ValueError):
                self.stage.receive(invalid, self.refs)

    def test_valid_checksum_does_not_allow_malformed_replies(self):
        head = self.messages[0][1][:-ENTRY.size]
        for a, b, p in ((1, 1, .7), (4, 3, .8), (2, 3, float("nan")), (0, 1, 1.01), (0, 1, .499)):
            invalid = head + ENTRY.pack(a, b, p)
            with self.assertRaises(ValueError):
                self.stage.receive([(0, invalid), self.messages[1]], self.refs |
                                   {0: sha256(invalid).hexdigest()})

    def test_equal_mixture_truncates_then_renormalizes_and_breaks_ties_by_id(self):
        replies, lost = consensus([self.first, self.other], 4)
        self.assertEqual(replies.labels.tolist(), [[0, 1], [2, 1]])
        torch.testing.assert_close(replies.first_weight, torch.tensor([.5, 2/3]))
        torch.testing.assert_close(lost, torch.tensor([.25, .25], dtype=torch.float64))

    def test_training_target_is_a_mixture_even_if_teachers_agree_with_gold(self):
        truth = torch.tensor([0, 1])
        for reply, expected in [(None, [[1., 0., 0., 0.], [0., 1., 0., 0.]]),
                                (self.first, [[.875, .125, 0., 0.], [0., .5, .25, .25]])]:
            ids, weights = targets(truth, 4, reply)
            probs = torch.zeros((2, 4)).scatter_add_(1, ids, weights)
            torch.testing.assert_close(probs, torch.tensor(expected))
            torch.testing.assert_close(weights.sum(1), torch.ones(2))

    def test_public_anchors_exclude_collisions_and_holdout(self):
        items = [{"text": f"Anchor {n}", "label": n // 10} for n in range(20)]
        items[-1]["text"] = items[-2]["text"]
        held = [{"text": transpose("Anchor 0"), "label": 1}]
        chosen, audit = public_anchors(items, held, 2)
        self.assertEqual(len(chosen), 17)
        self.assertEqual(audit["overlaps"], 1)
        self.assertEqual(audit["duplicate_rows"], 2)
        held[0]["label"] = 0
        self.assertEqual(public_anchors(items, held, 2)[1], audit)
        with self.assertRaises(ValueError):
            public_anchors(items[:-1], held, 2)

    def test_public_fit_matches_serial_reference_including_short_last_step(self):
        def make():
            root = nn.Module()
            root.block = nn.Module()
            root.block.lora_B = nn.ModuleDict({"default": nn.Linear(2, 1, bias=False)})
            nn.init.constant_(root.block.lora_B["default"].weight, .25)
            return root

        def losses(model, ids, mask, answers, pad):
            return (model.block.lora_B["default"](ids.float()).squeeze(-1) - answers[:, 0].float()).square()

        gold = torch.tensor([0, 1, 2, 1, 2])
        codec = SimpleNamespace(answers=torch.arange(4)[:, None], pad=9)
        x = torch.arange(10).view(5, 2)
        dataset = TensorDataset(x, x, gold[:, None], gold)
        teacher = Replies(torch.tensor([[2, 3], [2, 1], [1, 0], [0, 1], [3, 1]]),
                          torch.tensor([.8, .6, .7, .9, .55]))
        for replies in (None, teacher):
            model, reference = make(), make()
            with patch("fedllm.distill.supervised_losses", losses):
                steps = fit_public(model, codec, dataset, replies, batch=3, microbatch=2, lr=.01)
            self.assertEqual(steps, 2)
            optimizer = torch.optim.AdamW(reference.parameters(), lr=.01, weight_decay=0.)
            for batch in torch.randperm(5, generator=torch.Generator().manual_seed(42)).split(3):
                optimizer.zero_grad()
                for i in batch:
                    output = reference.block.lora_B["default"](x[i].float()).flatten()[0]
                    term = (output - gold[i]) ** 2
                    if replies:
                        a, b = teacher.labels[i]
                        p = teacher.first_weight[i]
                        term = .5 * (term + p * (output - a)**2 + (1-p) * (output - b)**2)
                    (term / len(batch)).backward()
                nn.utils.clip_grad_norm_(reference.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            torch.testing.assert_close(next(model.parameters()), next(reference.parameters()), rtol=1.e-6, atol=1.e-7)


if __name__ == "__main__":
    unittest.main()

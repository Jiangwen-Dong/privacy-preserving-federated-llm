import unittest

import torch
from torch import nn

from check_noise_control import simulated_average
from fedllm.prompt_dp import AdapterSpace
from fedllm.routing_plan import settings


class NegativeControlTests(unittest.TestCase):
    def simulate(self, kind, seed):
        layer = nn.Linear(2, 4, bias=False)
        original = torch.arange(1., 9.).view(4, 2)
        with torch.no_grad():
            layer.weight.copy_(original)
        space = AdapterSpace([layer], kind)
        trial = dict(settings("sft" if kind == "full" else "columns"), sizes=[200, 240, 255], noise_multiplier=4.)
        simulated_average(space, trial, seed)
        self.assertFalse(torch.equal(original, layer.weight))
        if kind == "columns":
            torch.testing.assert_close(layer.weight - original, nn.functional.normalize(original, dim=0) * space.vector())
        return layer.weight.detach()

    def test_control_can_repeat_both_spaces_and_changes_with_seed(self):
        for kind in ("full", "columns"):
            first = self.simulate(kind, 1)
            self.assertTrue(torch.equal(first, self.simulate(kind, 1)))
            self.assertFalse(torch.equal(first, self.simulate(kind, 2)))

    def test_only_reference_ring(self):
        space = AdapterSpace([nn.Linear(2, 4, bias=False)])
        for arm in ("once", "rloo", "columns"):
            with self.assertRaises(ValueError):
                simulated_average(space, dict(settings(arm), sizes=[200, 240, 255], noise_multiplier=3.), 3)

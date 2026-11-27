"""Accounting for fixed-size sampling and per-record DP-SGD."""

from dataclasses import dataclass, field

from dp_accounting import GaussianDpEvent, NeighboringRelation, SampledWithoutReplacementDpEvent
from dp_accounting.rdp import RdpAccountant


def training_epsilon(dataset_size, batch_size, noise_multiplier, steps, delta):
    """Compose each sampled Gaussian step under replacement adjacency."""
    event = SampledWithoutReplacementDpEvent(
        source_dataset_size=dataset_size,
        sample_size=batch_size,
        event=GaussianDpEvent(noise_multiplier),
    )
    accountant = RdpAccountant(neighboring_relation=NeighboringRelation.REPLACE_ONE)
    accountant.compose(event, count=steps)
    return float(accountant.get_epsilon(delta))


@dataclass
class PrivacyLedger:
    dataset_size: int
    batch_size: int
    clip: float
    noise_multiplier: float
    delta: float
    steps: int = field(init=False, default=0)

    @property
    def noise_stddev(self):
        return 2 * self.clip * self.noise_multiplier

    def epsilon_after(self, steps):
        return training_epsilon(
            self.dataset_size, self.batch_size, self.noise_multiplier, steps, self.delta
        )

    def evidence(self):
        return {
            "adjacency": "replace_one_record",
            "sampling": "uniform_fixed_size_without_replacement",
            "completed_private_steps": self.steps,
            "sum_l2_sensitivity": 2 * self.clip,
            "noise_stddev_on_sum": self.noise_stddev,
        }

"""Accounting for fixed-size sampling and per-record DP-SGD."""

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

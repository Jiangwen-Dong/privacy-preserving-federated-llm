"""Three-rank Gloo reference check; optionally inject a synthetic release interruption."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict

from fedllm.__main__ import reserve_round_update
from fedllm.data import synthetic_data
from fedllm.model import build_model
from fedllm.one_time import adapter_digest, mean_effective_tensors, mean_tensors, release_once
from fedllm.privacy import PrivacyLedger
from fedllm.release_journal import ReleaseJournal


def fixture(rank, variant):
    torch.manual_seed(123)
    model = build_model("synthetic", synthetic_data(0, 42, 8), torch.device("cpu"), freeze_lora_a=variant == "fixed-a")
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if weight.requires_grad and (variant != "head" or ".lora_" not in name):
                weight.add_(torch.randn_like(weight) * (rank + 1) / 20)
    return model


def reference_check(rank, nodes):
    for variant in ("head", "fixed-a", "effective"):
        model = fixture(rank, variant)
        local = [get_peft_model_state_dict(fixture(site, variant)) for site in range(nodes)]
        if variant == "effective":
            expected, _ = mean_effective_tensors(local)
        else:
            expected = mean_tensors(local)
            frozen = ".lora_" if variant == "head" else ".lora_A."
            expected.update({key: value for key, value in local[0].items() if frozen in key})
        buffers = []
        fingerprint, size = release_once(model, head_only=variant == "head", freeze_lora_a=variant == "fixed-a",
                                         rank=rank, nodes=nodes, reserve=lambda vector: buffers.append(vector.numel()))
        assert len(buffers) == 1 and size == 4 * buffers[0] * (nodes - 1 if rank == 0 else 1)
        observed = get_peft_model_state_dict(model)
        assert fingerprint == adapter_digest(observed)
        for key in expected:
            torch.testing.assert_close(observed[key], expected[key], rtol=1e-6, atol=1e-7)


def interrupted(rank, nodes, root, fault):
    from unittest.mock import patch
    from fedllm.aggregation import central_average
    model = fixture(rank, "fixed-a")
    ledger = PrivacyLedger(96, 4, 1, 1, 1e-5)
    journal = ReleaseJournal(root / f"node-{rank}.sqlite3", {"fixture": True, "rank": rank},
                             ledger, ledger.epsilon_after(4), initialize=fault == "before")
    journal.begin_run(fault)
    def reserve(vector):
        reserve_round_update(journal, fault, 1, 2, vector)
        if fault == "before" and rank == 0:
            os._exit(23)

    def exchange(*args, **kwargs):
        (root / f"{fault}-transport-{rank}").touch()
        result = central_average(*args, **kwargs)
        if fault == "after" and rank == 0:
            os._exit(24)
        return result

    with patch("fedllm.one_time.central_average", side_effect=exchange):
        release_once(model, head_only=False, freeze_lora_a=True, rank=rank, nodes=nodes, reserve=reserve)
    raise AssertionError("Expected interrupted release or cumulative cap refusal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", choices=("before", "after", "over-cap"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    dist.init_process_group("gloo")
    try:
        if args.fault:
            interrupted(dist.get_rank(), dist.get_world_size(), args.root, args.fault)
        else:
            reference_check(dist.get_rank(), dist.get_world_size())
            if dist.get_rank() == 0:
                print("Matched all three offline reference models")
    finally:
        dist.destroy_process_group()

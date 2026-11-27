"""Run under torchrun to check both aggregators on identical known inputs."""

from datetime import timedelta

import torch
import torch.distributed as dist

from fedllm.aggregation import aggregate_update


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        nodes = dist.get_world_size()
        assert nodes >= 2, "Use at least two torchrun ranks"
        inputs = torch.arange(nodes * 7, dtype=torch.float32).reshape(nodes, 7) / 13
        expected = inputs.mean(dim=0)
        payload_size = inputs[rank].numel() * inputs[rank].element_size()
        for round_no, mode in enumerate(("local", "ring", "central"), start=1):
            result, payload = aggregate_update(inputs[rank].clone(), mode, rank, nodes, round_no)
            torch.testing.assert_close(
                result, inputs[rank] if mode == "local" else expected, rtol=1e-6, atol=1e-7
            )
            if mode == "local":
                expected_payload = 0
            else:
                expected_payload = payload_size * (nodes - 1 if mode == "ring" or rank == 0 else 1)
            assert payload == expected_payload
        print(f"Rank {rank}: aggregation checks passed", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

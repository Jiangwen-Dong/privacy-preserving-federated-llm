"""Once-per-run fusion of site-local DP adapters with an identical result at every site."""

import hashlib
import math

import torch
from peft import get_peft_model_state_dict

from .aggregation import central_average, require_same_fingerprint


def mean_tensors(checkpoints):
    return {
        key: torch.stack([checkpoint[key] for checkpoint in checkpoints]).mean(dim=0)
        for key in checkpoints[0]
    }


def mean_effective_tensors(checkpoints):
    """Average LoRA products at equal weight and return factors at the original rank."""
    averaged = mean_tensors(checkpoints)
    error_squared = 0.0
    norm_squared = 0.0
    for a_key, weight in averaged.items():
        if not a_key.endswith(".lora_A.weight"):
            continue
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        rank = weight.shape[0]
        stacked_b = torch.cat([state[b_key].double() for state in checkpoints], dim=1)
        stacked_at = torch.cat([state[a_key].double().T for state in checkpoints], dim=1)
        # Work in the small span of the adapter factors instead of forming a dense update.
        q_b, r_b = torch.linalg.qr(stacked_b)
        q_a, r_a = torch.linalg.qr(stacked_at)
        u, singular, vh = torch.linalg.svd((r_b @ r_a.T) / len(checkpoints), full_matrices=False)
        root = singular[:rank].sqrt()
        averaged[b_key] = ((q_b @ u[:, :rank]) * root).to(weight.dtype).contiguous()
        averaged[a_key] = (root[:, None] * (vh[:rank] @ q_a.T)).to(weight.dtype).contiguous()
        error_squared += singular[rank:].square().sum().item()
        norm_squared += singular.square().sum().item()
    relative_error = math.sqrt(error_squared / norm_squared) if norm_squared else 0.0
    return averaged, relative_error


def adapter_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(f"{key}:{tuple(value.shape)}:{value.dtype}".encode())
        digest.update(memoryview(value.detach().cpu().contiguous().numpy()))
    return digest.hexdigest()


@torch.no_grad()
def release_once(model, *, head_only, freeze_lora_a, rank, nodes, reserve):
    state = get_peft_model_state_dict(model)
    selected = {key: tensor for key, tensor in sorted(state.items())
                if not ((head_only and ".lora_" in key) or (freeze_lora_a and ".lora_A." in key))}
    sizes = [weight.numel() for weight in selected.values()]
    vector = torch.cat([weight.detach().reshape(-1).cpu() for weight in selected.values()])

    def unpack(flat):
        return {key: part.view_as(selected[key]) for key, part in zip(selected, flat.split(sizes), strict=True)}

    def effective_mean(vectors):
        mean, _ = mean_effective_tensors([unpack(item) for item in vectors])
        return torch.cat([mean[key].flatten() for key in selected])

    reserve(vector)
    reducer = None if head_only or freeze_lora_a else effective_mean
    averaged = central_average(vector, rank, nodes, 1, reducer=reducer)
    for key, weight in unpack(averaged).items():
        selected[key].copy_(weight)
    fingerprint = adapter_digest(get_peft_model_state_dict(model))
    require_same_fingerprint(bytes.fromhex(fingerprint))
    sent = vector.numel() * vector.element_size() * (nodes - 1 if rank == 0 else 1)
    return fingerprint, sent

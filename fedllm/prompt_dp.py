"""Record-private gradients for frozen-A LoRA. One prompt may generate multiple trajectories."""

import random

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from .causal import decode, policy_losses, supervised_losses, trajectory_losses


def trainable_linears(model):
    """Require an exact one-to-one mapping from trainables to biasless LoRA B maps."""
    layers = [module for name, module in model.named_modules()
              if ".lora_B." in name and isinstance(module, nn.Linear) and module.weight.requires_grad]
    parameters = [p for p in model.parameters() if p.requires_grad]
    if (not layers or any(layer.bias is not None for layer in layers)
            or [id(p) for p in parameters] != [id(layer.weight) for layer in layers]
            or any(p.dtype != torch.float32 for p in parameters)):
        raise ValueError("Private training requires exactly the float32 LoRA B weights")
    return layers


class AdapterSpace:
    """Optimize B directly or one coefficient per fixed public B column."""

    def __init__(self, layers, kind="full"):
        self.layers = layers
        self.weights = [layer.weight for layer in layers]
        self.kind = kind
        if kind == "full":
            self.parameters = self.weights
        elif kind == "columns":
            self.base = [weight.detach().clone() for weight in self.weights]
            self.directions = [nn.functional.normalize(value, dim=0) for value in self.base]
            self.parameters = [nn.Parameter(value.new_zeros(value.shape[1])) for value in self.base]
        else:
            raise ValueError("Unknown adapter space")

    @torch.no_grad()
    def project(self, records):
        if self.kind == "full":
            return records
        pieces = records.split([value.numel() for value in self.base], dim=1)
        return torch.cat([(piece.view(len(records), *direction.shape) * direction).sum(dim=1)
                          for piece, direction in zip(pieces, self.directions, strict=True)], dim=1)

    @torch.no_grad()
    def refresh(self):
        if self.kind == "columns":
            for weight, base, direction, coefficient in zip(
                    self.weights, self.base, self.directions, self.parameters, strict=True):
                weight.copy_(base + direction * coefficient)

    @torch.no_grad()
    def vector(self):
        return parameters_to_vector(self.parameters)

    @torch.no_grad()
    def load(self, vector):
        for p, piece in zip(self.parameters, vector.split([p.numel() for p in self.parameters]), strict=True):
            p.copy_(piece.view_as(p))
        self.refresh()


class PromptGradients:
    """Collect the per-prompt outer products of the linear inputs and output derivatives.

    The backward loss must be a sum of independent prompt losses. Each loss already
    aggregates its answer tokens and all trajectories. No BatchNorm or cross-prompt
    rewards, clipping, or normalization may precede this operation.
    """

    def __init__(self, layers, prompts):
        if prompts < 1 or not layers:
            raise ValueError("Expected a nonempty batch of prompts and layers")
        self.layers = layers
        self.prompts = prompts
        self.gradients = {}
        self.handles = []

    def capture(self, layer, inputs, output):
        if not torch.is_grad_enabled():
            return  # rollout forward passes
        features = inputs[0].detach()
        if features.ndim != 3 or features.shape[0] % self.prompts:
            raise ValueError("Expected contiguous trajectories per prompt")

        def backward(derivative):
            if layer in self.gradients:
                raise ValueError("A LoRA layer was reused within a backward pass")
            x = features.reshape(self.prompts, -1, layer.in_features).float()
            dy = derivative.detach().reshape(self.prompts, -1, layer.out_features).float()
            self.gradients[layer] = torch.bmm(dy.transpose(1, 2), x).flatten(1)

        output.register_hook(backward)

    def __enter__(self):
        self.handles = [layer.register_forward_hook(self.capture) for layer in self.layers]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def records(self):
        if self.gradients.keys() != set(self.layers):
            raise ValueError("Missing prompt gradients")
        return torch.cat([self.gradients[layer] for layer in self.layers], dim=1)


@torch.no_grad()
def clip_and_sum(records, clip):
    values = records.nan_to_num(nan=0., posinf=0., neginf=0.)
    norm = values.norm(2, dim=1, keepdim=True)
    return (values * (clip / norm.clamp_min(1e-12)).clamp(max=1)).sum(0)


@torch.no_grad()
def set_private_gradient(parameters, clipped_sum, ledger, noise_rng):
    # One Gaussian vector per logical step. Independent of rollout randomness.
    noise = torch.randn(clipped_sum.shape, device=clipped_sum.device, dtype=torch.float32, generator=noise_rng)
    gradient = clipped_sum.add(noise, alpha=ledger.noise_stddev).div_(ledger.batch_size)
    pieces = gradient.split([p.numel() for p in parameters])
    for p, piece in zip(parameters, pieces, strict=True):
        p.grad = piece.view_as(p)


def gradient_batches(model, train, selected, codec, device, width, rollout_rng, samples, rollout_prompts):
    """Optionally generate more prompts at once than fit in the backward pass.

    All draws come from one unchanged policy. The generation schedule depends
    only on public batch sizes. Even zero-advantage groups are scored as usual.
    """
    for indices in selected.split(rollout_prompts or width):
        ids, mask, answers, _ = train[indices]
        batch = (ids.to(device), mask.to(device), answers.to(device))
        if not rollout_prompts:
            yield batch, None
            continue
        actions = decode(model, batch[0], batch[1], answers.shape[1], codec.eos, codec.pad,
                         generator=rollout_rng, samples=samples)
        for offset in range(0, len(indices), width):
            block = tuple(x[offset:offset+width] for x in batch)
            trajectories = tuple(x[offset*samples:(offset+width)*samples] for x in actions)
            yield block, trajectories


def private_step(model, space, train, optimizer, ledger, codec, objective, noise_rng, rollout_rng, *,
                 microbatch=16, samples=4, rollout_prompts=0):
    if objective not in ("sft", "rloo") or noise_rng is None or noise_rng is rollout_rng:
        raise ValueError("Expected SFT or RLOO and independent randomness")
    if ledger.dataset_size != len(train) or ledger.batch_size > len(train) or microbatch < 1:
        raise ValueError("Sampler and ledger disagree")
    if objective == "rloo" and (samples < 2 or rollout_rng is None):
        raise ValueError("RLOO requires independent sampled trajectories")
    if (not isinstance(rollout_prompts, int) or not 0 <= rollout_prompts <= ledger.batch_size
            or (rollout_prompts and objective != "rloo")):
        raise ValueError("Expected a feasible RLOO rollout batch")
    device = space.parameters[0].device
    selected = random.SystemRandom().sample(range(len(train)), ledger.batch_size)
    total = torch.zeros(sum(p.numel() for p in space.parameters), device=device)
    width = microbatch if objective == "sft" else max(1, microbatch // samples)
    for batch, actions in gradient_batches(model, train, torch.tensor(selected), codec, device, width,
                                           rollout_rng, samples, rollout_prompts):
        model.zero_grad(set_to_none=True)
        count = len(batch[0])
        with PromptGradients(space.layers, count) as collector:
            if objective == "sft":
                losses = supervised_losses(model, *batch, codec.pad)
            elif actions is not None:
                losses = trajectory_losses(model, *batch, actions, samples)
            else:
                losses = policy_losses(model, *batch, codec.eos, codec.pad, rollout_rng, samples)
            if losses.shape != (count,):
                raise ValueError("Each prompt must contribute exactly one loss")
            losses.sum().backward()
        total.add_(clip_and_sum(space.project(collector.records()), ledger.clip))
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    set_private_gradient(space.parameters, total, ledger, noise_rng)
    optimizer.step()
    space.refresh()
    ledger.steps += 1

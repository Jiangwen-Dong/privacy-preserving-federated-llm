"""Exchange sparse intent predictions on a fixed set of public prompts.

The packet binds sender and experiment metadata to a trusted public round
specification. A SHA-256 receipt is an integrity check, not authentication.
"""

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

import torch

from .causal import supervised_losses
from .data import manifest_digest
from .prompt_dp import trainable_linears

HEADER = Struct("<4s32sHHI")
ENTRY = Struct("<HHf")
MAGIC = b"ITF1"


@dataclass(frozen=True)
class Replies:
    labels: torch.Tensor
    first_weight: torch.Tensor

    def validate(self, count, classes):
        y, p = self.labels, self.first_weight
        if (y.shape != (count, 2) or y.dtype != torch.long or p.shape != (count,)
                or p.dtype != torch.float32 or y.device.type != "cpu" or p.device.type != "cpu"
                or (y < 0).any() or (y >= classes).any() or y[:, 0].eq(y[:, 1]).any()
                or not p.isfinite().all() or (p < .5).any() or (p > 1).any()):
            raise ValueError("Expected two distinct ranked intents and a finite probability per public prompt")


@dataclass(frozen=True)
class ReplyRound:
    context: str
    count: int
    classes: int
    participants: int

    def __post_init__(self):
        if (len(self.context) != 64 or len(bytes.fromhex(self.context)) != 32
                or not 0 < self.count < 2**32 or not 2 <= self.classes < 2**16
                or not 1 <= self.participants < 2**16):
            raise ValueError("Unsupported public reply specification")

    @classmethod
    def for_public(cls, prompts, names, run_id, stage, participants):
        if not run_id or not stage or len(set(names)) != len(names):
            raise ValueError("Expected a public run, stage and ordered intent names")
        context = manifest_digest(dict(prompts=prompts, names=names, run_id=run_id, stage=stage,
                                       participants=participants))
        return cls(context, len(prompts), len(names), participants)

    def header(self, sender):
        if type(sender) is not int or sender not in range(self.participants):
            raise ValueError("Unexpected sender")
        return HEADER.pack(MAGIC, bytes.fromhex(self.context), sender, self.classes, self.count)

    def encode(self, sender, replies):
        replies.validate(self.count, self.classes)
        return self.header(sender) + b"".join(
            ENTRY.pack(a, b, p) for (a, b), p in zip(
                replies.labels.tolist(), replies.first_weight.tolist(), strict=True))

    def receive(self, packets, expected_sha256):
        """Require exactly one integrity-checked response per member of this round."""
        members = set(range(self.participants))
        if set(expected_sha256) != members:
            raise ValueError("Missing or unexpected reference digests")
        by_sender = {}
        for sender, packet in packets:
            header = self.header(sender)
            if (sender in by_sender or not isinstance(packet, bytes) or not packet.startswith(header)
                    or len(packet) != HEADER.size + self.count * ENTRY.size
                    or sha256(packet).hexdigest() != expected_sha256[sender]):
                raise ValueError("Duplicate or inconsistent public reply packet")
            rows = list(ENTRY.iter_unpack(packet[HEADER.size:]))
            batch = Replies(torch.tensor([[a, b] for a, b, _ in rows], dtype=torch.long),
                            torch.tensor([p for _, _, p in rows], dtype=torch.float32))
            batch.validate(self.count, self.classes)
            by_sender[sender] = batch
        if by_sender.keys() != members:
            raise ValueError("Missing participant")
        return [by_sender[i] for i in range(self.participants)]


def consensus(batches, classes):
    """Equal peer mixture, then retain its two leading intents. Use label order to break ties."""
    if not batches or not len(batches[0].labels):
        raise ValueError("Expected a nonempty set of replies")
    n = len(batches[0].labels)
    scores = torch.zeros((n, classes), dtype=torch.float64)
    for reply in batches:
        reply.validate(n, classes)
        p = reply.first_weight.double()
        scores.scatter_add_(1, reply.labels, torch.stack((p, 1 - p), dim=1))
    scores.div_(len(batches))
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
    probs = scores.gather(1, ids)
    retained = probs.sum(1)
    result = Replies(ids, (probs[:, 0] / retained).float())
    result.validate(n, classes)
    return result, (1 - retained).clamp_min(0)


def targets(gold, classes, replies=None):
    """Identical numbers of prompts and padded completions for the two objectives."""
    if (gold.ndim != 1 or not len(gold) or gold.dtype != torch.long or gold.device.type != "cpu"
            or (gold < 0).any() or (gold >= classes).any()):
        raise ValueError("Invalid public intent targets")
    if replies is None:
        return gold[:, None].expand(-1, 3), torch.full((len(gold), 3), 1/3)
    replies.validate(len(gold), classes)
    p = replies.first_weight
    weights = torch.stack((torch.ones_like(p), p, 1 - p), dim=1) * .5
    return torch.cat((gold[:, None], replies.labels), dim=1), weights


def fit_public(model, codec, data, replies=None, *, batch=16, microbatch=4, lr=.0001, seed=42):
    """One public pass starting at the installed model. Never use on a private dataset."""
    if not 1 <= microbatch <= batch or lr <= 0:
        raise ValueError("Invalid public fitting settings")
    parameters = [layer.weight for layer in trainable_linears(model)]
    device = parameters[0].device
    labels, weights = targets(data.tensors[-1], len(codec.answers), replies)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))
    steps = 0
    for selected in indices.split(batch):
        optimizer.zero_grad(set_to_none=True)
        for group in selected.split(microbatch):
            ids, mask = data[group][:2]
            answers = codec.answers[labels[group].flatten()].to(device)
            losses = supervised_losses(model, ids.repeat_interleave(3, 0).to(device),
                                       mask.repeat_interleave(3, 0).to(device), answers, codec.pad)
            loss = (losses.view(len(group), 3) * weights[group].to(device)).sum() / len(selected)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        steps += 1
    optimizer.zero_grad(set_to_none=True)
    return steps

"""One transport for both aggregation topologies and comparable payload counts."""

import torch
import torch.distributed as dist
from flwr.server.strategy.aggregate import aggregate


def ring_average(update, rank, nodes):
    """Circulate each update once around the other peers and average locally."""
    previous_rank = (rank - 1) % nodes
    next_rank = (rank + 1) % nodes
    total = update.clone()
    outgoing = update
    for _ in range(nodes - 1):
        incoming = torch.empty_like(update)
        sent = dist.isend(outgoing, dst=next_rank)
        dist.recv(incoming, src=previous_rank)
        sent.wait()
        total.add_(incoming)
        outgoing = incoming
    return total.div_(nodes)


def central_average(update, rank, nodes):
    """Gather at rank zero, apply Flower FedAvg, and return the result to peers."""
    if rank != 0:
        dist.send(update, dst=0)
        dist.recv(update, src=0)
        return update

    peer_updates = [torch.empty_like(update) for _ in range(nodes - 1)]
    receives = [
        dist.irecv(peer_update, src=peer)
        for peer, peer_update in enumerate(peer_updates, start=1)
    ]
    for request in receives:
        request.wait()
    [mean] = aggregate([([item.numpy()], 1) for item in [update, *peer_updates]])
    averaged = torch.from_numpy(mean)
    sends = [dist.isend(averaged, dst=peer) for peer in range(1, nodes)]
    for request in sends:
        request.wait()
    return averaged


def aggregate_update(update, mode, rank, nodes):
    if mode == "local" or nodes == 1:
        return update, 0

    payload_bytes = update.numel() * update.element_size()
    if mode == "ring":
        return ring_average(update, rank, nodes), payload_bytes * (nodes - 1)
    peer_count = nodes - 1 if rank == 0 else 1
    return central_average(update, rank, nodes), payload_bytes * peer_count

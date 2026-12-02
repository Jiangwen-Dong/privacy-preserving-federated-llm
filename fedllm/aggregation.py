"""One transport for both aggregation topologies and comparable payload counts."""

import torch
import torch.distributed as dist
from flwr.server.strategy.aggregate import aggregate


def require_same_fingerprint(digest):
    local = torch.tensor(list(digest), dtype=torch.uint8)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, local)
    if any(not torch.equal(local, peer) for peer in peers):
        raise ValueError("Ranks disagree on the benchmark, run configuration, or initial model state")


def ring_average(update, rank, nodes, round_no):
    """Circulate each update once around the other peers and average locally."""
    previous_rank = (rank - 1) % nodes
    next_rank = (rank + 1) % nodes
    total = update.clone()
    outgoing = update
    for _ in range(nodes - 1):
        incoming = torch.empty_like(update)
        sent = dist.isend(outgoing, dst=next_rank, tag=round_no)
        dist.recv(incoming, src=previous_rank, tag=round_no)
        sent.wait()
        total.add_(incoming)
        outgoing = incoming
    return total.div_(nodes)


def central_average(update, rank, nodes, round_no, *, reducer=None):
    """Gather at rank zero, apply the reducer and return the result to peers."""
    if rank != 0:
        dist.send(update, dst=0, tag=round_no)
        dist.recv(update, src=0, tag=round_no)
        return update

    peer_updates = [torch.empty_like(update) for _ in range(nodes - 1)]
    receives = [
        dist.irecv(peer_update, src=peer, tag=round_no)
        for peer, peer_update in enumerate(peer_updates, start=1)
    ]
    for request in receives:
        request.wait()
    vectors = [update, *peer_updates]
    if reducer is None:
        [mean] = aggregate([([item.numpy()], 1) for item in vectors])
        averaged = torch.from_numpy(mean)
    else:
        averaged = reducer(vectors)
    sends = [dist.isend(averaged, dst=peer, tag=round_no) for peer in range(1, nodes)]
    for request in sends:
        request.wait()
    return averaged


def aggregate_update(update, mode, rank, nodes, round_no):
    if mode == "local" or nodes == 1:
        return update, 0

    payload_bytes = update.numel() * update.element_size()
    if mode == "ring":
        return ring_average(update, rank, nodes, round_no), payload_bytes * (nodes - 1)
    peer_count = nodes - 1 if rank == 0 else 1
    return central_average(update, rank, nodes, round_no), payload_bytes * peer_count

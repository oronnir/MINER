"""Block-diagonal multi-positive contrastive loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def miner_loss(zq: torch.Tensor, zg: torch.Tensor,
               pid_q: torch.Tensor, pid_g: torch.Tensor,
               tau: float = 0.1) -> torch.Tensor:
    """Symmetric multi-positive InfoNCE between a query and a gallery batch.

    ``S_ij = <zq_i, zg_j> / tau`` on l2-normalised embeddings; ``Y_ij = 1`` iff
    the identities match, so every identity forms a block of positives
    (cross-clothing matches) and all off-block entries are hard negatives.

    ``L = 1/2 (L_q->g + L_g->q)`` where each direction averages, over rows, the
    negative log-softmax mass of that row's positives.

    Args:
        zq, zg: ``[Nq, D]`` / ``[Ng, D]`` l2-normalised embeddings.
        pid_q, pid_g: ``[Nq]`` / ``[Ng]`` identity labels.
    """
    sim = zq @ zg.t() / tau
    pos = (pid_q.view(-1, 1) == pid_g.view(1, -1)).to(sim.dtype)

    def direction(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target / target.sum(dim=1, keepdim=True).clamp(min=1.0)
        return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    return 0.5 * (direction(sim, pos) + direction(sim.t(), pos.t()))

"""Soft hard-mining primitives (pure functions of embeddings and an RNG).

Everything is a sample from a softmax-like distribution rather than an argmax, so
look-alike identities and dissimilar views are drawn *more often* without always
returning the single hardest candidate.
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import torch


def _generator(rng: random.Random) -> torch.Generator:
    """Torch generator seeded from ``rng``: all draws are deterministic in ``rng`` alone."""
    g = torch.Generator()
    g.manual_seed(rng.getrandbits(63))
    return g


def sample_hard_negatives(centroids: torch.Tensor, k: int, temperature: float,
                          rng: random.Random) -> List[int]:
    """Row indices of ``k`` distinct identities, the first being a uniform anchor.

    The remaining ``k - 1`` rows are drawn without replacement with probability
    ``softmax(cos(c_i, c_anchor) / temperature)``: identities the model currently
    confuses with the anchor are favoured, and a lower temperature is harder.

    Args:
        centroids: ``[P, D]`` l2-normalised identity centroids.
        k: identities requested (clamped to ``P``: a batch never repeats an identity).
    """
    n = int(centroids.shape[0])
    k = min(int(k), n)
    anchor = rng.randrange(n)
    if k <= 1:
        return [anchor]
    sims = (centroids @ centroids[anchor]).double() / (temperature if temperature > 0 else 1.0)
    sims[anchor] = float("-inf")                    # the anchor's own cos = 1 must not set the scale
    probs = torch.softmax(sims, dim=0)
    reachable = (probs > 0).nonzero().flatten().tolist()
    if len(reachable) < k - 1:                      # too cold: take every reachable identity, fill uniformly
        taken = set(reachable) | {anchor}
        rest = [i for i in range(n) if i not in taken]
        rng.shuffle(rest)
        return [anchor] + reachable + rest[:k - 1 - len(reachable)]
    picked = torch.multinomial(probs, k - 1, replacement=False, generator=_generator(rng))
    return [anchor] + picked.tolist()


def sample_hard_positive_pair(embs: torch.Tensor, temperature: float, rng: random.Random,
                              cams: Optional[Sequence[int]] = None,
                              cross_cam_bonus: float = 0.0) -> Tuple[int, int]:
    """Row indices ``(i, j)``, ``i < j``, of a hard positive pair of one identity.

    Every image pair is drawn with probability proportional to
    ``((1 - cos)_+ + 1e-6) ** temperature`` (dissimilar views of the same person
    are the informative positives), optionally multiplied by
    ``1 + cross_cam_bonus`` when the two images come from different cameras.

    Args:
        embs: ``[n, D]`` l2-normalised embeddings of the identity's images, ``n >= 2``.
    """
    n = int(embs.shape[0])
    sim = embs @ embs.t()
    ii, jj = torch.triu_indices(n, n, offset=1)
    weights = ((1.0 - sim[ii, jj]).clamp(min=0.0) + 1e-6) ** max(temperature, 1e-6)
    if cross_cam_bonus > 0.0 and cams is not None:
        cam = torch.as_tensor(list(cams))
        weights = weights * (1.0 + cross_cam_bonus * (cam[ii] != cam[jj]).to(weights.dtype))
    pick = int(torch.multinomial(weights, 1, generator=_generator(rng)).item())
    return int(ii[pick]), int(jj[pick])


def disjoint_sides(n_items: int, i: int, j: int, n: int,
                   rng: random.Random) -> Tuple[List[int], List[int]]:
    """``n`` query and ``n`` gallery indices (of ``n_items``) that share no image.

    The mined pair anchors the two sides (``i`` -> query, ``j`` -> gallery); the
    other images are shuffled and halved between the sides, so a query never contains
    the very image its gallery does (a trivial cosine-1 positive). An identity with
    too few images repeats images *within* a side only.
    """
    pool = [k for k in range(n_items) if k != i and k != j]
    rng.shuffle(pool)
    cut = int(round(len(pool) / 2.0))
    pool_q, pool_g = pool[:cut], pool[cut:]

    def fill(seed: int, side: List[int]) -> List[int]:
        out = [seed]
        while len(out) < n:
            out.append(side[(len(out) - 1) % len(side)] if side else seed)
        return out

    return fill(i, pool_q), fill(j, pool_g)

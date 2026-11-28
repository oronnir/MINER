"""MINER batch sampler: soft hard negatives x soft hard positives.

A batch has ``m`` identities, each contributing ``n`` query and ``n`` gallery
images (``2 m n <= B_max``):

1. an anchor identity is drawn uniformly and ``m - 1`` further identities are
   drawn with probability ``softmax(cos(c_p, c_anchor) / T_neg)`` over identity
   centroids (soft hard negatives);
2. for every identity the query/gallery sides are built by a *split*:

   * ``two_crops``    -- one image pair is drawn with probability
     ``(1 - cos)^T_pos`` (soft hard positive: dissimilar views of one person),
     optionally boosted for cross-camera pairs; the pair anchors the query and
     gallery side, the remaining images are shared out between the sides without
     overlap (Celeb-Light, LTCC);
   * ``camera_role``  -- the query side is drawn from the dataset's query cameras
     and the gallery side from its gallery cameras, uniformly and without
     replacement (with replacement only when a camera pool is smaller than ``n``). PRCC encodes the
     outfit change in the camera (C = changed outfit), so this pair is
     cross-clothes by construction.

Centroids and image embeddings come from the model being trained and are
refreshed by the trainer (:meth:`MinerSampler.set_embeddings`).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .data.base import Record
from .mining import disjoint_sides, sample_hard_negatives, sample_hard_positive_pair

_MAX_TRIES = 20                 # resamples before settling for a batch with fewer identities


@dataclass
class Batch:
    query_idx: List[int]       # indices into the training record list
    gallery_idx: List[int]
    query_pid: List[int]
    gallery_pid: List[int]


class MinerSampler:
    def __init__(self, records: Sequence[Record], neg_temperature: float = 0.1,
                 pos_temperature: float = 4.0, split: str = "two_crops",
                 cross_cam_bonus: float = 0.0,
                 role_cams: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None,
                 seed: int = 1234) -> None:
        if split not in {"two_crops", "camera_role"}:
            raise ValueError("split must be 'two_crops' or 'camera_role'")
        if split == "camera_role" and not role_cams:
            raise ValueError("split='camera_role' needs role_cams=(query_cams, gallery_cams)")
        self.records = records
        self.neg_temperature, self.pos_temperature = float(neg_temperature), float(pos_temperature)
        self.split, self.cross_cam_bonus, self.role_cams = split, float(cross_cam_bonus), role_cams
        self.rng = random.Random(seed)

        # one entry per distinct image path (a repeated path would be a cosine-1 pair)
        seen, self.rows = set(), []
        for i, r in enumerate(records):
            if r.path not in seen:
                seen.add(r.path)
                self.rows.append(i)
        self.pids: List[int] = sorted({records[i].pid for i in self.rows})
        self.pid_row = {p: k for k, p in enumerate(self.pids)}
        self.pid_images: Dict[int, List[int]] = {p: [] for p in self.pids}
        for i in self.rows:
            self.pid_images[records[i].pid].append(i)

        self.centroids: Optional[torch.Tensor] = None           # [P, D]
        self.embeddings: Optional[Dict[int, torch.Tensor]] = None  # pid -> [n_p, D]

    # ------------------------------------------------------------------ setup
    def set_embeddings(self, embeddings: torch.Tensor) -> None:
        """(Re)build centroids and per-image embeddings; one row per training record."""
        e = F.normalize(embeddings.detach().float().cpu(), dim=1)
        self.embeddings = {p: e[idx] for p, idx in self.pid_images.items()}
        cent = torch.stack([self.embeddings[p].mean(0) for p in self.pids])
        self.centroids = F.normalize(cent, dim=1)

    # --------------------------------------------------------------- sampling
    def _draw(self, pool: List[int], n: int) -> List[int]:
        """``n`` images from ``pool``: distinct when the pool is large enough, else with replacement."""
        if len(pool) >= n:
            return self.rng.sample(pool, n)
        return [self.rng.choice(pool) for _ in range(n)]

    def _split(self, pid: int, n: int) -> Optional[Tuple[List[int], List[int]]]:
        imgs = self.pid_images[pid]
        if self.split == "camera_role":
            q_cams, g_cams = self.role_cams
            q_pool = [i for i in imgs if self.records[i].cam in q_cams]
            g_pool = [i for i in imgs if self.records[i].cam in g_cams]
            if not q_pool or not g_pool:
                return None
            return self._draw(q_pool, n), self._draw(g_pool, n)
        if len(imgs) < 2:
            return None
        cams = [self.records[i].cam for i in imgs]
        i, j = sample_hard_positive_pair(self.embeddings[pid], self.pos_temperature, self.rng,
                                         cams, self.cross_cam_bonus)
        q, g = disjoint_sides(len(imgs), i, j, n, self.rng)
        return [imgs[k] for k in q], [imgs[k] for k in g]

    def sample_batch(self, m: int, n: int) -> Batch:
        """A mined batch. Identities that cannot form a positive pair are skipped;
        after ``_MAX_TRIES`` the largest partial batch is returned."""
        if self.centroids is None:
            raise RuntimeError("call set_embeddings() before sampling")
        best: Optional[Batch] = None
        for _ in range(_MAX_TRIES):
            rows = sample_hard_negatives(self.centroids, m, self.neg_temperature, self.rng)
            batch = Batch([], [], [], [])
            for row in rows:
                pid = self.pids[row]
                sides = self._split(pid, n)
                if sides is None:
                    continue
                batch.query_idx += sides[0]
                batch.gallery_idx += sides[1]
                batch.query_pid += [pid] * len(sides[0])
                batch.gallery_pid += [pid] * len(sides[1])
            n_ids = len(set(batch.query_pid))
            if n_ids == len(rows):
                return batch
            if n_ids >= 2 and (best is None or n_ids > len(set(best.query_pid))):
                best = batch
        if best is None:
            raise RuntimeError("could not assemble a batch of at least two identities")
        return best

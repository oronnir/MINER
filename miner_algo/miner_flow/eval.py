"""Rank-k / mAP evaluation for (clothes-changing) person re-identification."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .data.base import Record

PROTOCOLS = {"market", "standard", "clothes", "single_shot"}
_RANKS = (1, 5, 10)


def _score(qf: torch.Tensor, gf: torch.Tensor, q_lab: Dict[str, torch.Tensor], g_lab: Dict[str, torch.Tensor],
           protocol: str, chunk: int) -> Dict[str, float]:
    """CMC / mAP over the queries, computed ``chunk`` queries at a time on the features' device.

    Gallery items dropped by ``protocol`` are removed from the ranking; queries whose identity
    has no remaining gallery item are skipped.
    """
    hits_at = torch.zeros(len(_RANKS), dtype=torch.float64)
    ap_sum, n_valid = 0.0, 0
    for s in range(0, qf.shape[0], chunk):
        q_pid = q_lab["pid"][s:s + chunk, None]
        order = torch.argsort(2.0 - 2.0 * qf[s:s + chunk] @ gf.t(), dim=1)      # nearest first
        same_id = g_lab["pid"][order] == q_pid
        keep = torch.ones_like(same_id)
        if protocol in ("standard", "clothes"):
            drop = g_lab["cam"][order] == q_lab["cam"][s:s + chunk, None]
            if protocol == "clothes":
                drop |= g_lab["clothes"][order] == q_lab["clothes"][s:s + chunk, None]
            keep = ~(same_id & drop)
        hits = same_id & keep
        n_hits = hits.sum(dim=1)
        rows = n_hits > 0
        if not rows.any():
            continue
        hits, keep, n_hits = hits[rows], keep[rows], n_hits[rows]
        rank = keep.cumsum(dim=1)                                              # 1-based rank among kept items
        first = torch.where(hits, rank, torch.full_like(rank, rank.shape[1] + 1)).min(dim=1).values
        hits_at += torch.stack([(first <= k).sum() for k in _RANKS]).double().cpu()
        precision = hits.cumsum(dim=1) / rank.clamp(min=1)
        ap_sum += float(((precision * hits).sum(dim=1) / n_hits).sum())
        n_valid += int(rows.sum())
    if n_valid == 0:
        raise ValueError("no query identity appears in the gallery")
    out = {f"rank{k}": float(v) / n_valid for k, v in zip(_RANKS, hits_at)}
    out.update(mAP=ap_sum / n_valid, num_queries=n_valid)
    return out


def evaluate(qf: torch.Tensor, gf: torch.Tensor, query: Sequence[Record], gallery: Sequence[Record],
             protocol: str, gallery_draws: Optional[List[List[int]]] = None,
             device: Optional[str] = None, chunk: Optional[int] = None) -> Dict[str, float]:
    """CMC and mAP between query and gallery features, in percent.

    Features are l2-normalised and ranked by squared Euclidean distance. ``protocol`` selects
    which gallery items are ignored per query, see :class:`miner_flow.data.base.EvalSplit`.
    Queries are ranked ``chunk`` at a time on ``device`` (CUDA when available); by default the
    chunk keeps the ranking tensors near 1 GB (about 30 bytes per query-gallery pair).
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {sorted(PROTOCOLS)}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    qf = F.normalize(qf.float(), dim=1).to(dev)
    gf = F.normalize(gf.float(), dim=1).to(dev)
    labels = lambda recs: {k: torch.tensor([getattr(r, k) for r in recs], device=dev)
                           for k in ("pid", "cam", "clothes")}
    q_lab, g_lab = labels(query), labels(gallery)
    chunk = chunk or max(1, min(4096, 2 ** 25 // max(1, len(gallery))))

    if protocol == "single_shot":
        if not gallery_draws:
            raise ValueError("single_shot needs gallery_draws")
        runs = []
        for d in gallery_draws:
            idx = torch.tensor(d, device=dev)
            runs.append(_score(qf, gf[idx], q_lab, {k: v[idx] for k, v in g_lab.items()}, "market", chunk))
        out = {k: sum(r[k] for r in runs) / len(runs) for k in ("rank1", "rank5", "rank10", "mAP")}
        out["num_queries"] = runs[0]["num_queries"]
    else:
        out = _score(qf, gf, q_lab, g_lab, protocol, chunk)
    return {k: (v * 100.0 if k != "num_queries" else v) for k, v in out.items()}

"""Variance controller: splits a fixed image budget between identities and
samples per identity.

A batch holds ``m`` identities with ``n`` query and ``n`` gallery images each,
so ``2 m n <= B``. The estimator error of the gradient decomposes into a
between-identity part (reduced by more identities) and a within-identity part
(reduced by more images per identity)::

    E(m, n) = tr(S_B) / m + tr(S_W) / (2 n)        s.t.  2 m n = B

whose minimiser is ``n* = sqrt(B tr(S_W) / (4 tr(S_B)))``, ``m* = B / (2 n*)``.
The two traces are estimated online from the gradient of the loss with respect
to the (normalised) embeddings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass(frozen=True)
class TraceEstimate:
    tr_w: float          # within-identity gradient variance trace
    tr_b: float          # between-identity gradient variance trace (bias corrected)
    valid: bool


def estimate_traces(grad_q: torch.Tensor, grad_g: torch.Tensor,
                    pid_q: torch.Tensor, pid_g: torch.Tensor) -> TraceEstimate:
    """One-way ANOVA estimate of ``tr(Sigma_W)`` and ``tr(Sigma_B)``.

    Queries and galleries of the same identity form one group. With
    ``phi_p`` the mean gradient of identity ``p`` and ``mu`` the mean of the
    ``phi_p``::

        tr_W = sum_p sum_{x in p} ||g(x) - phi_p||^2 / sum_p (N_p - 1)
        tr_B = sum_p ||phi_p - mu||^2 / (m - 1)  -  tr_W / mean(N_p)

    ``tr_B`` can be negative after the bias correction; the caller decides what to do.
    """
    grads = torch.cat([grad_q, grad_g], dim=0).float()
    pids = torch.cat([pid_q, pid_g], dim=0).long()
    if not bool(torch.isfinite(grads).all()):
        return TraceEstimate(float("nan"), float("nan"), False)

    uniq, inverse, counts = torch.unique(pids, return_inverse=True, return_counts=True)
    m = int(uniq.numel())
    if m < 2:
        return TraceEstimate(float("nan"), float("nan"), False)
    dof = int((counts - 1).sum().item())
    if dof <= 0:
        return TraceEstimate(float("nan"), float("nan"), False)

    sums = torch.zeros(m, grads.shape[1], dtype=grads.dtype, device=grads.device)
    sums.index_add_(0, inverse, grads)
    cnt = counts.to(grads.dtype).unsqueeze(1)
    phi = sums / cnt                                           # [m, d]

    within = (grads * grads).sum() - (cnt.squeeze(1) * (phi * phi).sum(dim=1)).sum()
    tr_w = max(float(within.item()) / dof, 0.0)

    between_raw = ((phi - phi.mean(dim=0, keepdim=True)) ** 2).sum() / (m - 1)
    n_bar = float(counts.float().mean().item())
    tr_b = float(between_raw.item()) - tr_w / n_bar
    if not (math.isfinite(tr_w) and math.isfinite(tr_b)):
        return TraceEstimate(float("nan"), float("nan"), False)
    return TraceEstimate(tr_w, tr_b, True)


def continuous_allocation(tr_w: float, tr_b: float, budget: int) -> Tuple[float, float]:
    """Closed-form ``(m*, n*)`` of the budget-constrained risk (``n*`` per side)."""
    n_star = math.sqrt(budget * tr_w / (4.0 * tr_b))
    return budget / (2.0 * n_star), n_star


def project_composition(tr_b: float, tr_w: float, budget: int, min_m: int = 2,
                        min_n: int = 2) -> Tuple[int, int]:
    """Integer ``(m, n)`` minimising ``tr_b / m + tr_w / (2 n)`` subject to ``2 m n <= budget``.

    For a given ``n`` the largest feasible ``m = budget // (2 n)`` is never worse, so only ``n`` is
    searched (ties go to the smaller ``n``). This is the integer rounding of the closed form
    :func:`continuous_allocation`.
    """
    if tr_b <= 0.0 or tr_w <= 0.0:
        raise ValueError("traces must be positive")
    n_max = budget // (2 * min_m)
    if n_max < min_n:
        raise ValueError(f"budget {budget} too small for min_m={min_m}, min_n={min_n}")
    risk = lambda n: tr_b / (budget // (2 * n)) + tr_w / (2.0 * n)
    n = min(range(min_n, n_max + 1), key=risk)
    return budget // (2 * n), n


class VarianceController:
    """EMA-smoothed variance traces -> integer batch composition ``(m, n)``.

    ``observe`` is called every step; ``update`` every ``update_interval`` steps once
    ``warmup_steps`` have passed. Until the first usable estimate (and whenever the
    traces are unusable) the previous composition is kept.
    """

    def __init__(self, budget: int, init: Tuple[int, int], ema_decay: float = 0.01,
                 update_interval: int = 100, warmup_steps: int = 50, min_m: int = 2,
                 min_n: int = 2) -> None:
        if not 0.0 < ema_decay <= 1.0:
            raise ValueError("ema_decay must be in (0, 1]")
        if 2 * min_m * min_n > budget or 2 * init[0] * init[1] > budget:
            raise ValueError("composition does not fit the budget")
        self.budget, self.ema_decay = int(budget), float(ema_decay)
        self.update_interval, self.warmup_steps = int(update_interval), int(warmup_steps)
        self.min_m, self.min_n = min_m, min_n
        self.ema_w: Optional[float] = None
        self.ema_b: Optional[float] = None
        self.n_obs = 0
        self.current: Tuple[int, int] = tuple(init)

    def observe(self, est: TraceEstimate) -> None:
        """EMA update. A non-positive ``tr_b`` (possible after bias correction)
        is not folded in, so the ratio stays well defined."""
        if not est.valid:
            return
        a = self.ema_decay
        self.ema_w = est.tr_w if self.ema_w is None else (1 - a) * self.ema_w + a * est.tr_w
        if est.tr_b > 0.0:
            self.ema_b = est.tr_b if self.ema_b is None else (1 - a) * self.ema_b + a * est.tr_b
        self.n_obs += 1

    def due(self, step: int) -> bool:
        """True on the steps where the composition is re-computed."""
        return step >= max(1, self.warmup_steps) and step % self.update_interval == 0

    def update(self) -> dict:
        """Recompute the composition; keeps the previous one if the traces are unusable."""
        info = {"m": self.current[0], "n": self.current[1], "updated": False, "tr_w": self.ema_w, "tr_b": self.ema_b, "n_obs": self.n_obs}
        if self.ema_w is None or self.ema_b is None or self.ema_w <= 0.0 or self.ema_b <= 0.0:
            return info
        self.current = project_composition(self.ema_b, self.ema_w, self.budget, self.min_m, self.min_n)
        m_star, n_star = continuous_allocation(self.ema_w, self.ema_b, self.budget)
        info.update(m=self.current[0], n=self.current[1], updated=True, m_star=m_star, n_star=n_star)
        return info

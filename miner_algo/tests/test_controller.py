import math
import random

import pytest
import torch

from miner_flow.controller import (VarianceController, TraceEstimate, continuous_allocation,
                                   estimate_traces, project_composition)


def _risk(tr_b, tr_w, m, n):
    return tr_b / m + tr_w / (2 * n)


def test_projection_balanced_traces():
    # equal traces, B=174: (14, 6) and (12, 7) tie on risk; the smaller n wins
    assert project_composition(1.0, 1.0, 174) == (14, 6)
    assert project_composition(1.0, 1.0, 64) == (8, 4)


@pytest.mark.parametrize("ratio", [0.05, 0.3, 1.0, 4.0, 25.0, 400.0])
def test_projection_respects_budget_and_minimums(ratio):
    m, n = project_composition(ratio, 1.0, 174, 2, 2)
    assert 2 * m * n <= 174 and m >= 2 and n >= 2


def test_projection_is_the_integer_optimum():
    rng = random.Random(0)
    for _ in range(200):
        tr_b, tr_w = math.exp(rng.uniform(-4, 4)), math.exp(rng.uniform(-4, 4))
        budget, min_m, min_n = rng.choice([64, 174, 300]), rng.choice([1, 2, 3]), rng.choice([1, 2])
        m, n = project_composition(tr_b, tr_w, budget, min_m, min_n)
        feasible = [(mm, nn) for nn in range(min_n, budget + 1) for mm in range(min_m, budget + 1)
                    if 2 * mm * nn <= budget]
        best = min(_risk(tr_b, tr_w, mm, nn) for mm, nn in feasible)
        assert _risk(tr_b, tr_w, m, n) <= best * (1 + 1e-12)


def test_projection_trades_identities_for_images():
    few_ids = project_composition(0.1, 1.0, 174)       # intra-person variance dominates
    many_ids = project_composition(10.0, 1.0, 174)     # inter-person variance dominates
    assert few_ids[0] < many_ids[0] and few_ids[1] > many_ids[1]


def test_projection_matches_continuous_optimum():
    tr_w, tr_b, budget = 3.0, 1.0, 174
    m_star, n_star = continuous_allocation(tr_w, tr_b, budget)
    assert math.isclose(2 * m_star * n_star, budget)
    m, n = project_composition(tr_b, tr_w, budget, 1, 1)
    assert abs(n - n_star) <= 1.0 and abs(m - m_star) <= 2.0


def test_projection_rejects_bad_input():
    with pytest.raises(ValueError):
        project_composition(-1.0, 1.0, 174)
    with pytest.raises(ValueError):
        project_composition(1.0, 1.0, 7, 2, 2)


def _brute_force(gq, gg, pq, pg):
    g, p = torch.cat([gq, gg]).double(), torch.cat([pq, pg])
    ids = p.unique()
    phis = torch.stack([g[p == i].mean(0) for i in ids])
    dof = sum(int((p == i).sum()) - 1 for i in ids)
    tr_w = sum(float(((g[p == i] - g[p == i].mean(0)) ** 2).sum()) for i in ids) / dof
    n_bar = len(p) / len(ids)
    tr_b = float(((phis - phis.mean(0)) ** 2).sum()) / (len(ids) - 1) - tr_w / n_bar
    return tr_w, tr_b


def test_estimate_traces_matches_definition():
    torch.manual_seed(0)
    pq = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2])
    pg = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2])
    gq, gg = torch.randn(8, 5), torch.randn(8, 5)
    est = estimate_traces(gq, gg, pq, pg)
    w, b = _brute_force(gq, gg, pq, pg)
    assert est.valid and math.isclose(est.tr_w, w, rel_tol=1e-5) and math.isclose(est.tr_b, b, rel_tol=1e-4)


def test_estimate_traces_recovers_variance_components():
    torch.manual_seed(1)
    m, n, d = 400, 6, 4
    mu = torch.randn(m, d) * 2.0                       # per-identity mean gradient: tr(S_B) = 4 * d
    g = mu.repeat_interleave(n, 0) + torch.randn(m * n, d) * 0.5    # tr(S_W) = 0.25 * d
    pid = torch.arange(m).repeat_interleave(n)
    est = estimate_traces(g[: m * n // 2], g[m * n // 2:], pid[: m * n // 2], pid[m * n // 2:])
    assert est.valid
    assert abs(est.tr_w - 0.25 * d) < 0.1 * 0.25 * d * 4
    assert abs(est.tr_b - 4.0 * d) < 0.2 * 4.0 * d


def test_estimate_traces_invalid_inputs():
    z = torch.zeros(2, 3)
    assert not estimate_traces(z, z, torch.tensor([0, 0]), torch.tensor([0, 0])).valid          # one identity
    assert not estimate_traces(z, z, torch.tensor([0, 1]), torch.tensor([2, 3])).valid          # no within dof
    bad = torch.full((2, 3), float("nan"))
    assert not estimate_traces(bad, z, torch.tensor([0, 1]), torch.tensor([0, 1])).valid


def test_controller_schedule_and_fallback():
    c = VarianceController(174, (8, 4), ema_decay=0.5, update_interval=100, warmup_steps=50)
    assert [s for s in range(1, 401) if c.due(s)] == [100, 200, 300, 400]
    assert VarianceController(174, (8, 4), update_interval=20, warmup_steps=50).due(60)
    assert not VarianceController(174, (8, 4), update_interval=20, warmup_steps=50).due(40)
    assert c.update()["updated"] is False and c.current == (8, 4)       # nothing observed yet

    c.observe(TraceEstimate(1.0, -1.0, True))                              # negative tr_b is not folded in
    assert c.ema_b is None and c.update()["updated"] is False
    c.observe(TraceEstimate(1.0, 1.0, True))
    info = c.update()
    assert info["updated"] and c.current == (14, 6) and (info["m"], info["n"]) == c.current
    c.observe(TraceEstimate(float("nan"), float("nan"), False))
    assert c.n_obs == 2


def test_controller_ema():
    c = VarianceController(174, (8, 4), ema_decay=0.25)
    c.observe(TraceEstimate(4.0, 2.0, True))
    c.observe(TraceEstimate(8.0, 6.0, True))
    assert math.isclose(c.ema_w, 0.75 * 4.0 + 0.25 * 8.0) and math.isclose(c.ema_b, 0.75 * 2.0 + 0.25 * 6.0)

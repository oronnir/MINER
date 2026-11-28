import pytest
import torch

from miner_flow.data.base import Record
from miner_flow.eval import evaluate


def _r(pid, cam=0, clothes=0):
    return Record("x", pid, cam, clothes)


# one query (pid 0, cam 0, outfit 0); gallery in order of increasing distance:
G = [_r(0, 0, 0),    # same pid, same cam, same outfit  (nearest)
     _r(1, 1, 0),    # other identity
     _r(0, 1, 0),    # same pid, other cam, same outfit
     _r(0, 1, 1)]    # same pid, other cam, other outfit (farthest)
Q = [_r(0, 0, 0)]


def _feats():
    q = torch.tensor([[1.0, 0.0]])
    g = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]])
    return q, g


def test_market_keeps_everything():
    q, g = _feats()
    r = evaluate(q, g, Q, G, "market")
    assert r["rank1"] == 100.0 and abs(r["mAP"] - 100.0 * (1 + 2 / 3 + 3 / 4) / 3) < 1e-4


def test_standard_drops_same_camera():
    q, g = _feats()
    r = evaluate(q, g, Q, G, "standard")                 # remaining ranking: other id, same-pid, same-pid
    assert r["rank1"] == 0.0 and r["rank5"] == 100.0
    assert abs(r["mAP"] - 100.0 * (1 / 2 + 2 / 3) / 2) < 1e-4


def test_clothes_drops_same_camera_and_same_outfit():
    q, g = _feats()
    r = evaluate(q, g, Q, G, "clothes")                  # remaining: other id, then the other-outfit image
    assert r["rank1"] == 0.0 and abs(r["mAP"] - 100.0 * (1 / 2)) < 1e-4


def test_single_shot_averages_draws():
    q, g = _feats()
    gallery = [_r(0, 0), _r(1, 0), _r(0, 0), _r(1, 0)]
    r = evaluate(q, g, Q, gallery, "single_shot", gallery_draws=[[0, 1], [2, 1], [2, 3]])
    # pid 0 is ranked first in draws 1 and 3, second in draw 2 -> rank-1 = (100 + 0 + 100) / 3
    assert abs(r["rank1"] - 200.0 / 3) < 1e-4 and r["rank5"] == 100.0


def test_errors():
    q, g = _feats()
    with pytest.raises(ValueError):
        evaluate(q, g, Q, G, "nope")
    with pytest.raises(ValueError):
        evaluate(q, g, Q, G, "single_shot")
    with pytest.raises(ValueError):
        evaluate(q, g, Q, [_r(7)] * 4, "market")         # query identity missing from the gallery


def test_filtered_galleries_of_different_sizes():
    # after filtering, query 0 keeps 2 gallery items and query 1 keeps 3: ranks must still be scored
    q = [_r(0, 0, 0), _r(1, 0, 0)]
    g = [_r(0, 0, 0), _r(0, 1, 1), _r(1, 1, 1), _r(2, 1, 0)]
    r = evaluate(torch.eye(2), torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]), q, g, "clothes")
    assert r["num_queries"] == 2 and r["rank1"] == 100.0


def test_chunking_does_not_change_results():
    torch.manual_seed(0)
    q = [_r(i % 5, i % 3, i % 2) for i in range(23)]
    g = [_r(i % 5, (i + 1) % 3, i % 2) for i in range(41)]
    qf, gf = torch.randn(23, 8), torch.randn(41, 8)
    a, b = evaluate(qf, gf, q, g, "clothes", chunk=4), evaluate(qf, gf, q, g, "clothes", chunk=1000)
    assert all(abs(a[k] - b[k]) < 1e-4 for k in ("rank1", "rank5", "mAP"))

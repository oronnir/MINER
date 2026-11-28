import torch
import torch.nn.functional as F

from miner_flow.loss import miner_loss


def _naive(zq, zg, pq, pg, tau):
    logits = zq @ zg.t() / tau
    pos = (pq[:, None] == pg[None, :]).float()
    rows = [-(torch.log_softmax(logits[i], 0)[pos[i] > 0]).mean() for i in range(len(pq)) if pos[i].any()]
    cols = [-(torch.log_softmax(logits[:, j], 0)[pos[:, j] > 0]).mean() for j in range(len(pg)) if pos[:, j].any()]
    return 0.5 * (torch.stack(rows).sum() / len(pq) + torch.stack(cols).sum() / len(pg))


def test_matches_naive_loss():
    torch.manual_seed(0)
    zq, zg = F.normalize(torch.randn(6, 8), dim=1), F.normalize(torch.randn(7, 8), dim=1)
    pq, pg = torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0, 1, 1, 2, 2, 2, 0])
    assert torch.allclose(miner_loss(zq, zg, pq, pg, 0.1), _naive(zq, zg, pq, pg, 0.1), atol=1e-6)


def test_loss_decreases_when_positives_align():
    torch.manual_seed(0)
    z = F.normalize(torch.randn(4, 8), dim=1)
    pid = torch.arange(4)
    aligned = miner_loss(z, z, pid, pid, 0.1)
    shuffled = miner_loss(z, z.roll(1, 0), pid, pid, 0.1)
    assert aligned < shuffled


def test_rows_without_positive_contribute_nothing():
    zq = F.normalize(torch.randn(3, 4), dim=1).requires_grad_()
    zg = F.normalize(torch.randn(3, 4), dim=1)
    loss = miner_loss(zq, zg, torch.tensor([0, 1, 2]), torch.tensor([5, 6, 7]), 0.1)
    loss.backward()
    assert float(loss.detach()) == 0.0 and torch.count_nonzero(zq.grad) == 0

import random
from collections import Counter

import torch
import torch.nn.functional as F

from miner_flow.data.base import Record
from miner_flow.mining import disjoint_sides, sample_hard_negatives, sample_hard_positive_pair
from miner_flow.sampling import MinerSampler


def test_negatives_distinct_and_anchored():
    c = F.normalize(torch.randn(10, 6), dim=1)
    rng = random.Random(0)
    for k in (2, 5, 10, 25):                      # k above the number of identities is clamped
        rows = sample_hard_negatives(c, k, 0.1, rng)
        assert len(rows) == len(set(rows)) == min(k, 10)


def test_negatives_favour_similar_identities():
    base = F.normalize(torch.randn(6), dim=0)
    close = F.normalize(base + 0.05 * torch.randn(6), dim=0)
    far = [F.normalize(torch.randn(6), dim=0) for _ in range(8)]
    c = torch.stack([base, close] + far)
    rng, hits = random.Random(0), Counter()
    for _ in range(400):
        rows = sample_hard_negatives(c, 2, 0.1, rng)
        if rows[0] == 0:
            hits[rows[1]] += 1
    assert hits[1] > 0.5 * sum(hits.values())


def test_positive_pair_prefers_dissimilar_views_and_cross_camera():
    e = F.normalize(torch.tensor([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]]), dim=1)
    rng = random.Random(0)
    pairs = Counter(sample_hard_positive_pair(e, 4.0, rng) for _ in range(300))
    assert pairs[(0, 1)] < 0.05 * 300 and all(i < j for i, j in pairs)
    cams = [0, 0, 1]
    r1, r2 = random.Random(1), random.Random(1)
    plain = Counter(sample_hard_positive_pair(e, 0.0, r1, cams) for _ in range(600))
    boosted = Counter(sample_hard_positive_pair(e, 0.0, r2, cams, 4.0) for _ in range(600))
    cross = lambda cnt: sum(v for (i, j), v in cnt.items() if cams[i] != cams[j])
    assert cross(boosted) > cross(plain)


def test_disjoint_sides():
    rng = random.Random(0)
    for n_items, n in [(10, 4), (3, 4), (2, 3), (6, 7), (9, 1)]:
        q, g = disjoint_sides(n_items, 0, 1, n, rng)
        assert len(q) == len(g) == n and q[0] == 0 and g[0] == 1
        assert not (set(q) & set(g))


def _records(n_pids=6, per_cam=3):
    rec = []
    for pid in range(n_pids):
        for cam in range(3):
            for j in range(per_cam):
                rec.append(Record(f"{pid}_{cam}_{j}.jpg", pid, cam, 0 if cam < 2 else 1))
    return rec


def test_sampler_camera_role_split():
    rec = _records()
    s = MinerSampler(rec, split="camera_role", role_cams=((2,), (0, 1)), seed=0)
    s.set_embeddings(torch.randn(len(rec), 8))
    for _ in range(20):
        b = s.sample_batch(4, 3)
        assert len(set(b.query_pid)) == 4 and len(b.query_idx) == len(b.gallery_idx) == 12
        assert all(rec[i].cam == 2 for i in b.query_idx) and all(rec[i].cam in (0, 1) for i in b.gallery_idx)
        assert [rec[i].pid for i in b.query_idx] == b.query_pid


def test_sampler_camera_role_no_repeats_when_pool_suffices():
    rec = _records(per_cam=6)                            # 6 images in cam C, 12 in cams A/B per identity
    s = MinerSampler(rec, split="camera_role", role_cams=((2,), (0, 1)), seed=0)
    s.set_embeddings(torch.randn(len(rec), 8))
    for _ in range(50):
        b = s.sample_batch(3, 6)
        for side in (b.query_idx, b.gallery_idx):
            for k in range(0, len(side), 6):
                assert len(set(side[k:k + 6])) == 6
    q, g = s._split(0, 8)                                # cam C pool (6) < n: falls back to repeats
    assert len(q) == len(g) == 8 and len(set(g)) == 8


def test_sampler_two_crops_split():
    rec = _records()
    s = MinerSampler(rec, split="two_crops", cross_cam_bonus=2.0, seed=0)
    s.set_embeddings(torch.randn(len(rec), 8))
    for _ in range(20):
        b = s.sample_batch(5, 4)
        assert len(set(b.query_pid)) == 5
        for pid in set(b.query_pid):
            q = {i for i, p in zip(b.query_idx, b.query_pid) if p == pid}
            g = {i for i, p in zip(b.gallery_idx, b.gallery_pid) if p == pid}
            assert not (q & g) and all(rec[i].pid == pid for i in q | g)


def test_sampler_skips_identities_without_pair():
    rec = _records(4) + [Record("lonely.jpg", 99, 0, 0)]
    s = MinerSampler(rec, split="two_crops", seed=0)
    s.set_embeddings(torch.randn(len(rec), 8))
    for _ in range(30):                                  # never crashes; the lonely identity is skipped
        assert 99 not in s.sample_batch(5, 2).query_pid


def test_hard_negatives_survive_a_cold_temperature():
    # the anchor's own similarity (cos = 1) must not underflow every other identity to probability 0
    import random
    import torch.nn.functional as F
    torch.manual_seed(0)
    c = F.normalize(torch.randn(30, 8), dim=1)
    c[1] = F.normalize(c[0] + 0.05 * torch.randn(8), dim=0)
    c[2:] = -c[0] + 0.01 * torch.randn(28, 8)                 # everything else far away: cos ~ -1
    c = F.normalize(c, dim=1)
    from miner_flow.mining import sample_hard_negatives
    for t in range(20):
        rng = random.Random(t)
        while True:
            rows = sample_hard_negatives(c, 3, 0.001, rng)
            if rows[0] == 0:
                break
        assert rows[1] == 1                                    # the look-alike is drawn first, not a uniform pick

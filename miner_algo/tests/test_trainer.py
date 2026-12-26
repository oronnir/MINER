import json

import pytest
import torch
import torch.nn as nn

from miner_flow import MinerConfig, MinerTrainer, load_dataset
from miner_flow.transforms import RandomCrop, RandomErasing, default_transforms


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 4, 3, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
                                 nn.Flatten(), nn.Linear(16, 8))

    def forward(self, x):
        return self.net(x)


def _cfg(tmp_path, **kw):
    base = dict(device="cpu", num_workers=0, prefetch=1, epochs=2, warmup_epochs=1, lr=1e-2, warmup_lr=1e-3,
                update_interval=3, warmup_steps=3, init_m=3, init_n=2, min_m=2, min_n=1,
                output_dir=str(tmp_path / "run"), eval_every=1)
    return MinerConfig.for_dataset(kw.pop("name", "celeb_light"), **{**base, **kw})


def test_fit_smoke_celeb(celeb_root, tmp_path):
    ds = load_dataset("celeb_light", str(celeb_root))
    cfg = _cfg(tmp_path)
    hist = MinerTrainer(Tiny(), ds, cfg).fit()
    assert [h["epoch"] for h in hist] == [0, 1, 2]
    for h in hist:
        m = h["metrics"]["cc"]
        assert 0.0 <= m["rank1"] <= 100.0 and 0.0 <= m["mAP"] <= 100.0
    out = tmp_path / "run"
    assert (out / "best.pt").exists() and (out / "last.pt").exists() and (out / "history.json").exists()
    log = [json.loads(line) for line in (out / "controller_log.jsonl").read_text().splitlines()]
    assert log and all(2 * r["m"] * r["n"] <= cfg.budget for r in log)
    assert min(r["step"] for r in log) >= cfg.warmup_steps


def test_fit_smoke_prcc_camera_role(prcc_root, tmp_path):
    ds = load_dataset("prcc", str(prcc_root))
    cfg = _cfg(tmp_path, name="prcc", epoch_length="pids", init_m=3)
    hist = MinerTrainer(Tiny(), ds, cfg).fit()
    assert set(hist[-1]["metrics"]) == {"cc", "sc"}
    assert {"rank1", "mAP", "rank1_ss", "mAP_ss"} <= set(hist[-1]["metrics"]["cc"])   # whole gallery + single-shot


class SizeRecorder(Tiny):
    def __init__(self):
        super().__init__()
        self.sizes = set()

    def forward(self, x):
        self.sizes.add(tuple(x.shape[2:]))
        return super().forward(x)


def test_fit_at_non_square_image_size(celeb_root, tmp_path):
    ds = load_dataset("celeb_light", str(celeb_root))
    model = SizeRecorder()
    cfg = _cfg(tmp_path, epochs=1, image_size=[64, 32])          # a YAML list works too
    hist = MinerTrainer(model, ds, cfg).fit()
    assert [h["epoch"] for h in hist] == [0, 1]
    assert model.sizes == {(64, 32)}                                # train, refresh and eval batches
    assert json.loads((tmp_path / "run" / "config.json").read_text())["image_size"] == [64, 32]


def test_fixed_composition_when_not_adaptive(celeb_root, tmp_path):
    ds = load_dataset("celeb_light", str(celeb_root))
    MinerTrainer(Tiny(), ds, _cfg(tmp_path, adaptive=False, epochs=1)).fit()
    assert (tmp_path / "run" / "controller_log.jsonl").read_text() == ""


def test_learning_rate_schedule():
    t = MinerTrainer(Tiny(), None, MinerConfig(device="cpu"))
    lrs = [t.lr_at(e) for e in range(60)]
    assert lrs[0] == pytest.approx(7.8125e-7) and lrs[9] == pytest.approx(7.8125e-7 + 9 * (5e-6 - 7.8125e-7) / 10)
    assert all(a < b for a, b in zip(lrs[:9], lrs[1:10]))                    # linear warm-up
    assert lrs[10] == pytest.approx(5e-6)                                     # cosine starts at lr after warm-up
    assert lrs[35] == pytest.approx(5e-7 + 0.5 * 4.5e-6, rel=1e-6)          # halfway through the cosine
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
    assert t.lr_at(60) == pytest.approx(5e-7) and lrs[-1] > 5e-7


def test_presets():
    assert MinerConfig().budget == 174
    p, l, c = (MinerConfig.for_dataset(n) for n in ("prcc", "ltcc", "celeb_light"))
    assert (p.split, l.split, c.split) == ("camera_role", "two_crops", "two_crops")
    assert l.cross_cam_bonus == 2.0 and p.cross_cam_bonus == c.cross_cam_bonus == 0.0
    assert [(x.init_m, x.init_n) for x in (p, l, c)] == [(8, 4), (8, 2), (7, 4)]
    paper = MinerConfig.paper("prcc", "eva_clip")
    assert (paper.epochs, paper.lr, paper.update_interval, paper.ema_decay, paper.budget) == (30, 1e-6, 20, 0.025, 174)
    with pytest.raises(ValueError):
        MinerConfig.for_dataset("market")


def test_transforms():
    from PIL import Image
    train, test = default_transforms()
    img = Image.new("RGB", (40, 80), (120, 60, 30))
    assert train(img).shape == test(img).shape == (3, 224, 224)
    train, test = default_transforms(size=(448, 224))
    assert train(img).shape == test(img).shape == (3, 448, 224)
    assert RandomCrop(1.0)(img).size == img.size
    x = torch.zeros(3, 32, 32)
    assert (RandomErasing(1.0)(x) != 0).any() and (RandomErasing(0.0)(torch.zeros(3, 8, 8)) == 0).all()


def test_augmentation_probabilities():
    t = MinerTrainer(Tiny(), None, MinerConfig(device="cpu", erase_prob=0.0, crop_prob=0.25))
    crop, flip, erase = t.train_tf.transforms[1], t.train_tf.transforms[2], t.train_tf.transforms[-1]
    assert (crop.p, flip.p, erase.p) == (0.25, 0.5, 0.0)


def test_image_size_config():
    from PIL import Image
    assert MinerConfig().image_size == (224, 224)
    t = MinerTrainer(Tiny(), None, MinerConfig(device="cpu", image_size=[448, 224]))
    img = Image.new("RGB", (40, 80), (120, 60, 30))
    assert t.train_tf(img).shape == t.eval_tf(img).shape == (3, 448, 224)


def test_augmentation_is_seeded():
    import random
    from PIL import Image
    train, _ = default_transforms()
    img = Image.new("RGB", (40, 80))
    img.putdata([(i % 251, (3 * i) % 253, (7 * i) % 255) for i in range(40 * 80)])
    a = [train(img, random.Random(s)) for s in range(8)]
    b = [train(img, random.Random(s)) for s in range(8)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not all(torch.equal(a[0], x) for x in a[1:])                  # different seeds, different views


def test_normalisation_follows_the_model():
    m = Tiny()
    m.pretrained_cfg = {"mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25)}
    norm = MinerTrainer(m, None, MinerConfig(device="cpu")).eval_tf.transforms[-1]
    assert tuple(norm.mean) == (0.5, 0.5, 0.5) and tuple(norm.std) == (0.25, 0.25, 0.25)
    norm = MinerTrainer(Tiny(), None, MinerConfig(device="cpu")).eval_tf.transforms[-1]
    assert tuple(norm.mean) == (0.485, 0.456, 0.406)


def test_no_weight_decay_on_biases_norms_and_embeddings():
    class WithEmbed(Tiny):
        def __init__(self):
            super().__init__()
            self.pos_embed = nn.Parameter(torch.zeros(1, 4, 8))
            self.norm = nn.LayerNorm(8)

        def no_weight_decay(self):
            return {"pos_embed"}

    m = WithEmbed()
    opt = MinerTrainer(m, None, MinerConfig(device="cpu", weight_decay=0.05))._make_optimizer()
    decay = {n: g["weight_decay"] for (n, _), g in zip(m.named_parameters(), opt.param_groups)}
    assert decay["pos_embed"] == decay["norm.weight"] == decay["net.0.bias"] == 0.0
    assert decay["net.0.weight"] == decay["net.4.weight"] == 0.05


def test_wrapped_model_keeps_normalisation_and_decay_rules():
    inner = Tiny()
    inner.pretrained_cfg = {"mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25)}
    inner.pos_embed = nn.Parameter(torch.zeros(1, 4, 8))
    inner.no_weight_decay = lambda: {"pos_embed"}

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner
            self.cam_embed = nn.Parameter(torch.zeros(3, 8))

        def no_weight_decay(self):
            return {"cam_embed"}

    m = Wrapper()
    t = MinerTrainer(m, None, MinerConfig(device="cpu"))
    assert tuple(t.eval_tf.transforms[-1].mean) == (0.5, 0.5, 0.5)
    decay = {n: g["weight_decay"] for (n, _), g in zip(m.named_parameters(), t._make_optimizer().param_groups)}
    assert decay["inner.pos_embed"] == decay["cam_embed"] == 0.0 and decay["inner.net.0.weight"] > 0



def test_prefetch_order_does_not_depend_on_timing(celeb_root):
    # how far the prefetch thread ran ahead before a composition change or a refresh must not
    # change the batches that are consumed afterwards
    import time
    from miner_flow.sampling import MinerSampler
    from miner_flow.trainer import _Prefetcher
    ds = load_dataset("celeb_light", str(celeb_root))
    torch.manual_seed(0)
    emb = torch.randn(len(ds.train), 8)
    tf = default_transforms()[1]
    runs = []
    for depth, wait in ((6, 0.5), (1, 0.0)):
        sampler = MinerSampler(ds.train, 0.1, 4.0, seed=1)
        sampler.set_embeddings(emb)
        p = _Prefetcher(sampler, ds.train, tf, (3, 2), depth=depth, workers=1, seed=7)
        try:
            time.sleep(wait)
            got = [p.get().batch.query_idx for _ in range(2)]
            p.set_composition((2, 2))
            time.sleep(wait)
            got += [p.get().batch.query_idx for _ in range(2)]
            p.set_embeddings(emb)
            got += [p.get().batch.query_idx for _ in range(2)]
        finally:
            p.close()
        runs.append(got)
    assert runs[0] == runs[1]

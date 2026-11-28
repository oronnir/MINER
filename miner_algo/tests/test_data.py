from miner_flow import load_dataset
from miner_flow.data.prcc import single_shot_draws


def test_celeb_light(celeb_root):
    ds = load_dataset("celeb_light", str(celeb_root))
    assert ds.num_train_ids == 6 and len(ds.train) == 48
    assert {r.cam for r in ds.train} == {0} and {r.clothes for r in ds.train} == {0}   # no usable camera / outfit labels
    (split,) = ds.eval_splits
    assert split.name == "cc" and split.protocol == "market" and len(split.query) == 12 and len(split.gallery) == 18
    assert ds.role_cams is None


def test_ltcc(ltcc_root):
    ds = load_dataset("ltcc", str(ltcc_root))
    assert ds.num_train_ids == 4 and {r.cam for r in ds.train} == {0, 1, 2}        # c1..c3 -> 0..2
    assert [(s.name, s.protocol) for s in ds.eval_splits] == [("cc", "clothes"), ("general", "standard")]
    assert len(ds.eval_splits[0].gallery) == 16
    assert ds.train[0].pid == 0                                                    # contiguous ids


def test_prcc(prcc_root):
    ds = load_dataset("prcc", str(prcc_root))
    assert ds.num_train_ids == 4 and ds.role_cams == ((2,), (0, 1))
    assert {(r.cam, r.clothes) for r in ds.train} == {(0, 0), (1, 0), (2, 1)}      # C = changed outfit
    cc, sc = ds.eval_splits
    assert cc.name == "cc" and {r.cam for r in cc.query} == {2} and {r.cam for r in cc.gallery} == {0}
    assert sc.name == "sc" and {r.cam for r in sc.query} == {1}
    assert cc.protocol == "standard" and len(cc.gallery_draws) == 10
    for draw in cc.gallery_draws:                                                  # one gallery image per identity
        assert sorted(cc.gallery[i].pid for i in draw) == [20, 21, 22]
    assert cc.gallery_draws == single_shot_draws(cc.gallery)                       # deterministic


def test_prcc_accepts_rgb_folder(prcc_root):
    assert len(load_dataset("prcc", str(prcc_root / "rgb")).train) == len(load_dataset("prcc", str(prcc_root)).train)


def test_unknown_dataset():
    import pytest
    with pytest.raises(ValueError):
        load_dataset("market", ".")

"""PRCC.

Layout (``root`` is the folder holding ``rgb/``, or ``rgb/`` itself)::

    rgb/train/<pid>/{A,B,C}_*.jpg
    rgb/test/{A,B,C}/<pid>/*.jpg

Cameras A and B show the same outfit, C a different one: A is the gallery, B the
same-clothes query (``sc``) and C the clothes-changing query (``cc``). Evaluation ranks
the whole gallery, the protocol the reported numbers were produced with; single-shot
(one random gallery image per identity, 10 draws, averaged) is also reported as
``rank1_ss`` / ``mAP_ss``.
Training pairs a camera-C query side with a camera-A/B gallery side.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

from .base import EvalSplit, Record, ReIDDataset, list_images, relabel

_CAM = {"A": 0, "B": 1, "C": 2}
_CLOTHES = {"A": 0, "B": 0, "C": 1}     # C = the changed outfit
SINGLE_SHOT_DRAWS = 10
SINGLE_SHOT_SEED = 3


def single_shot_draws(gallery: List[Record], draws: int = SINGLE_SHOT_DRAWS,
                      seed: int = SINGLE_SHOT_SEED) -> List[List[int]]:
    """``draws`` lists of gallery indices, each holding one random image per identity."""
    by_pid: Dict[int, List[int]] = {}
    for i, r in enumerate(gallery):
        by_pid.setdefault(r.pid, []).append(i)
    rng = random.Random(seed)
    return [[rng.choice(idx) for idx in by_pid.values()] for _ in range(draws)]


def load_prcc(root: str) -> ReIDDataset:
    base = Path(root)
    rgb = base / "rgb" if (base / "rgb").is_dir() else base

    train: List[Record] = []
    for pdir in sorted(p for p in (rgb / "train").iterdir() if p.is_dir()):
        for img in list_images(pdir):
            c = img.name[0]
            train.append(Record(str(img), int(pdir.name), _CAM[c], _CLOTHES[c]))

    test = {c: [] for c in "ABC"}
    for c in "ABC":
        for pdir in sorted(p for p in (rgb / "test" / c).iterdir() if p.is_dir()):
            for img in list_images(pdir):
                test[c].append(Record(str(img), int(pdir.name), _CAM[c], _CLOTHES[c]))

    draws = single_shot_draws(test["A"])
    return ReIDDataset(
        name="prcc",
        train=relabel(train),
        role_cams=((_CAM["C"],), (_CAM["A"], _CAM["B"])),     # changed outfit vs original outfit
        eval_splits=[
            EvalSplit("cc", query=test["C"], gallery=test["A"], protocol="standard", gallery_draws=draws),
            EvalSplit("sc", query=test["B"], gallery=test["A"], protocol="standard", gallery_draws=draws),
        ],
    )

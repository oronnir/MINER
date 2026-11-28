"""LTCC.

Layout (``root`` is the folder holding ``train/``, ``query/``, ``test/``)::

    train|query|test/<pid>_<clothes>_c<cam>_<img>.png

``query`` against ``test`` (the gallery) is evaluated twice: clothes-changing
(``cc``: same-camera and same-clothes gallery items of the query identity are
dropped) and ``general`` (same-camera items dropped).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

from .base import EvalSplit, Record, ReIDDataset, list_images, relabel

_NAME = re.compile(r"^(\d+)_(\d+)_c(\d+)")


def _read(directory: Path) -> List[Record]:
    out: List[Record] = []
    for img in list_images(directory):
        m = _NAME.match(img.name)
        if m is None:
            continue
        pid, clothes, cam = (int(g) for g in m.groups())
        out.append(Record(str(img), pid, cam - 1, clothes))
    return out


def load_ltcc(root: str) -> ReIDDataset:
    base = Path(root)
    query, gallery = _read(base / "query"), _read(base / "test")
    return ReIDDataset(
        name="ltcc",
        train=relabel(_read(base / "train")),
        eval_splits=[
            EvalSplit("cc", query=query, gallery=gallery, protocol="clothes"),
            EvalSplit("general", query=query, gallery=gallery, protocol="standard"),
        ],
    )

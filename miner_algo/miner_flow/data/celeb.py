"""Celeb-reID-light.

Layout (``root`` is the folder holding ``train/``, ``query/``, ``gallery/``)::

    train|query|gallery/<pid>_<image>_<camera>.jpg

The dataset has no usable camera or outfit labels (the third field is a constant
placeholder), so every image gets camera 0 and one outfit per identity, training
mines image pairs only by appearance, and evaluation scores the whole gallery.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

from .base import EvalSplit, Record, ReIDDataset, list_images, relabel

_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)")


def _read(directory: Path) -> List[Record]:
    out: List[Record] = []
    for img in list_images(directory):
        m = _NAME.match(img.name)
        if m is None:
            continue
        out.append(Record(str(img), int(m.group(1)), 0, 0))
    return out


def load_celeb(root: str) -> ReIDDataset:
    base = Path(root)
    return ReIDDataset(
        name="celeb_light",
        train=relabel(_read(base / "train")),
        eval_splits=[EvalSplit("cc", query=_read(base / "query"),
                               gallery=_read(base / "gallery"), protocol="market")],
    )

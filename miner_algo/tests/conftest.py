"""Tiny fake datasets on disk (real 16x16 images, correct file names)."""
import random
from pathlib import Path

import pytest
from PIL import Image


def _img(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed)
    Image.new("RGB", (16, 16), tuple(rnd.randrange(256) for _ in range(3))).save(path)


@pytest.fixture
def celeb_root(tmp_path):
    k = 0
    for split, n in (("train", 8), ("query", 2), ("gallery", 3)):
        for pid in range(1, 7):
            for j in range(n):
                k += 1
                _img(tmp_path / split / f"{pid}_{j}_0.jpg", k)
    return tmp_path


@pytest.fixture
def ltcc_root(tmp_path):
    k = 0
    for split, n in (("train", 6), ("query", 2), ("test", 4)):
        for pid in range(1, 5):
            for j in range(n):
                k += 1
                _img(tmp_path / split / f"{pid:03d}_{j % 2 + 1}_c{j % 3 + 1}_{j:06d}.png", k)
    return tmp_path


@pytest.fixture
def prcc_root(tmp_path):
    k = 0
    rgb = tmp_path / "rgb"
    for pid in (10, 11, 12, 13):
        for cam in "ABC":
            for j in range(3):
                k += 1
                _img(rgb / "train" / f"{pid:03d}" / f"{cam}_cropped_rgb{j:03d}.jpg", k)
    for pid in (20, 21, 22):
        for cam in "ABC":
            for j in range(3):
                k += 1
                _img(rgb / "test" / cam / f"{pid:03d}" / f"cropped_rgb{j:03d}.jpg", k)
    return tmp_path

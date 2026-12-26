"""Default image transforms (224x224 unless ``size`` is given; ImageNet statistics unless the model
declares its own)."""
from __future__ import annotations

import math
import random
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ERASE_FILL = (0.4914, 0.4822, 0.4465)


class RandomCrop:
    """With probability ``p`` enlarge by 1/8 and take a random crop of the original size."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Image.Image, rng: random.Random = random) -> Image.Image:
        if rng.uniform(0, 1) >= self.p:
            return img
        w, h = img.size
        nw, nh = int(round(w * 1.125)), int(round(h * 1.125))
        img = img.resize((nw, nh), Image.BILINEAR)
        x, y = int(round(rng.uniform(0, nw - w))), int(round(rng.uniform(0, nh - h)))
        return img.crop((x, y, x + w, y + h))


class RandomFlip:
    """Horizontal flip with probability ``p``."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Image.Image, rng: random.Random = random) -> Image.Image:
        return img.transpose(Image.FLIP_LEFT_RIGHT) if rng.uniform(0, 1) < self.p else img


class RandomErasing:
    """Erase a random rectangle of a normalised ``[C, H, W]`` tensor with ``fill`` (Zhong et al.)."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: torch.Tensor, rng: random.Random = random) -> torch.Tensor:
        if rng.uniform(0, 1) >= self.p:
            return img
        c, height, width = img.shape
        for _ in range(100):
            target = rng.uniform(0.02, 0.4) * height * width
            aspect = rng.uniform(0.3, 1.0 / 0.3)
            h, w = int(round(math.sqrt(target * aspect))), int(round(math.sqrt(target / aspect)))
            if w < width and h < height:
                y, x = rng.randint(0, height - h), rng.randint(0, width - w)
                for k in range(c):
                    img[k, y:y + h, x:x + w] = ERASE_FILL[k if c == 3 else 0]
                return img
        return img


_RANDOM = (RandomCrop, RandomFlip, RandomErasing)


class SeededCompose:
    """``T.Compose`` whose random steps draw from a given ``random.Random``, so a batch's
    augmentation is reproducible regardless of which thread decodes which image."""

    def __init__(self, transforms: List[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, img, rng: Optional[random.Random] = None):
        rng = rng or random
        for t in self.transforms:
            img = t(img, rng) if isinstance(t, _RANDOM) else t(img)
        return img


def default_transforms(mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD,
                       crop_p: float = 0.5, flip_p: float = 0.5,
                       erase_p: float = 0.5,
                       size: Tuple[int, int] = (224, 224)) -> Tuple[Callable, Callable]:
    """Return ``(train_transform, eval_transform)`` at ``size`` = (height, width); each augmentation
    has its own probability."""
    size = tuple(size)
    train = SeededCompose([
        T.Resize(size), RandomCrop(crop_p), RandomFlip(flip_p),
        T.ToTensor(), T.Normalize(mean, std), RandomErasing(erase_p),
    ])
    test = T.Compose([T.Resize(size), T.ToTensor(), T.Normalize(mean, std)])
    return train, test

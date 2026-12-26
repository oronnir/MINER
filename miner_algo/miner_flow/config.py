"""Hyper-parameters.

Defaults are the recipe validated on PRCC / LTCC / Celeb-Light with image budget
``B_max = 174``. ``MinerConfig.for_dataset`` applies the per-dataset differences
(sampler split, base composition, epoch length). ``MinerConfig.paper`` is the
alternative schedule listed in the paper text.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple


@dataclass
class MinerConfig:
    # --- loss -------------------------------------------------------------
    tau: float = 0.1                      # softmax temperature of the contrastive loss

    # --- batch composition (variance controller) --------------------------
    budget: int = 174                     # B_max: images per batch, 2 * m * n <= budget
    adaptive: bool = True                 # False -> keep (init_m, init_n) fixed
    update_interval: int = 100            # controller commits a new <m, n> every T steps
    warmup_steps: int = 50                # hold the base composition for the first steps
    ema_decay: float = 0.01               # EMA rate of the variance traces
    min_m: int = 2                        # minimum identities per batch
    min_n: int = 2                        # minimum images per identity and side (n)
    init_m: int = 8                       # base composition before the first commit
    init_n: int = 4                       # images per identity and side

    # --- soft hard-mining sampler -----------------------------------------
    neg_temperature: float = 0.1          # identities ~ softmax(cos / T): lower = harder negatives
    pos_temperature: float = 4.0          # image pairs ~ (1 - cos)^T: higher = harder positives
    split: str = "two_crops"              # "two_crops" | "camera_role" (see sampling.py)
    cross_cam_bonus: float = 0.0          # two_crops: weight x (1 + bonus) for cross-camera pairs
    refresh_epochs: int = 1               # re-embed the train set every k epochs; 0 = never

    # --- optimisation -----------------------------------------------------
    epochs: int = 60
    lr: float = 5e-6
    weight_decay: float = 0.05
    bias_lr_factor: float = 2.0           # lr multiplier for bias parameters
    momentum: float = 0.9
    warmup_epochs: int = 10
    warmup_lr: float = 7.8125e-7          # lr at the first warm-up epoch
    final_lr_ratio: float = 0.1           # cosine decays to final_lr_ratio * lr
    epoch_length: str = "images"          # steps per epoch: "images" = len(train) // (m * n), "pids" = #identities
    image_size: Tuple[int, int] = (224, 224)  # (height, width) of train and eval images
    crop_prob: float = 0.5                # train augmentation probabilities; all 0 = no augmentation
    flip_prob: float = 0.5
    erase_prob: float = 0.5               # random erasing
    amp: str = "auto"                     # "auto" (fp16 on CUDA) | "fp16" | "bf16" | "none"
    seed: int = 1234

    # --- evaluation / io --------------------------------------------------
    eval_every: int = 1
    select_metric: str = "sum"            # best checkpoint by "rank1", "mAP" or "sum" (rank1 + mAP)
    eval_batch_size: int = 128
    num_workers: int = 8                  # image-loading threads
    prefetch: int = 2                     # batches prepared ahead of the GPU
    output_dir: str = "./miner_runs"
    device: str = "cuda"

    # ---------------------------------------------------------------- presets
    @classmethod
    def for_dataset(cls, name: str, **overrides) -> "MinerConfig":
        """Config for ``prcc``, ``ltcc`` or ``celeb_light`` (keyword overrides win)."""
        try:
            preset = _DATASET_PRESETS[name.lower()]
        except KeyError:
            raise ValueError(f"unknown dataset {name!r}; choose from {sorted(_DATASET_PRESETS)}") from None
        return replace(cls(), **{**preset, **overrides})

    @classmethod
    def paper(cls, name: str, init: str = "differ", **overrides) -> "MinerConfig":
        """Schedule listed in the paper text instead of the default recipe.

        ``init="differ"``: 20 epochs, lr 2e-7 (re-ID pretrained start).
        ``init="eva_clip"``: 30 epochs, lr 1e-6 (EVA-CLIP start).
        """
        if init not in _PAPER_SCHEDULES:
            raise ValueError(f"init must be one of {sorted(_PAPER_SCHEDULES)}")
        return cls.for_dataset(name, **{**_PAPER_BASE, **_PAPER_SCHEDULES[init], **overrides})


# base composition (m, n), sampler split and epoch length per dataset
_DATASET_PRESETS = {
    "prcc": dict(init_m=8, init_n=4, split="camera_role", epoch_length="pids"),
    "ltcc": dict(init_m=8, init_n=2, split="two_crops", cross_cam_bonus=2.0, epoch_length="pids"),
    "celeb_light": dict(init_m=7, init_n=4, split="two_crops", epoch_length="images"),
}

_PAPER_BASE = dict(update_interval=20, ema_decay=0.025, warmup_steps=0, min_n=1,
                   weight_decay=0.01, warmup_epochs=1)
_PAPER_SCHEDULES = {
    "differ": dict(epochs=20, lr=2e-7, warmup_lr=2e-9),
    "eva_clip": dict(epochs=30, lr=1e-6, warmup_lr=1e-8),
}

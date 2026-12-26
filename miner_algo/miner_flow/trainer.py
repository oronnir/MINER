"""Single-stage MINER finetuning loop around any embedding model."""
from __future__ import annotations

import json
import math
import queue
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import MinerConfig
from .controller import VarianceController, estimate_traces
from .data.base import Record, ReIDDataset
from .eval import evaluate
from .loss import miner_loss
from .sampling import Batch, MinerSampler
from .transforms import IMAGENET_MEAN, IMAGENET_STD, SeededCompose, default_transforms

# (model, images [B,3,H,W], camera ids [B] or None) -> embeddings [B,D]
EmbedFn = Callable[[nn.Module, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]


def _default_embed(model: nn.Module, images: torch.Tensor, cams: Optional[torch.Tensor]) -> torch.Tensor:
    return model(images)


def _load(path: str, transform: Callable, seed: Optional[int] = None) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if seed is not None and isinstance(transform, SeededCompose):
            return transform(img, random.Random(seed))
        return transform(img)


class _RecordDataset(Dataset):
    def __init__(self, records: Sequence[Record], transform: Callable) -> None:
        self.records, self.transform = records, transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        return _load(r.path, self.transform), r.cam


@dataclass
class _Item:
    version: int
    k: int                       # batch number: batch k is sampled from an RNG seeded with (seed, k)
    batch: Batch
    q_images: torch.Tensor
    g_images: torch.Tensor


class _Prefetcher:
    """Samples and decodes batches in background threads.

    Batch ``k`` is drawn (sampling and augmentation) from an RNG seeded with ``(seed, k)``.
    Changing the composition or the embeddings bumps a version and restarts production at the
    next batch to be consumed; batches prepared with older state are dropped by :meth:`get`.
    Which batches a run trains on therefore depends only on the seed, not on thread timing.
    """

    def __init__(self, sampler: MinerSampler, records: Sequence[Record], transform: Callable,
                 comp: Tuple[int, int], depth: int, workers: int, seed: int = 0) -> None:
        self.sampler, self.records, self.transform = sampler, records, transform
        self.comp, self.version, self.seed = tuple(comp), 0, seed
        self.next_k = self.consumed = 0
        self.lock = threading.Lock()
        self.queue: "queue.Queue" = queue.Queue(maxsize=max(1, depth))
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_composition(self, comp: Tuple[int, int]) -> None:
        with self.lock:
            self.comp, self.version, self.next_k = tuple(comp), self.version + 1, self.consumed

    def set_embeddings(self, embeddings: torch.Tensor) -> None:
        with self.lock:
            self.sampler.set_embeddings(embeddings)
            self.version, self.next_k = self.version + 1, self.consumed

    def _run(self) -> None:
        try:
            while not self.stop.is_set():
                with self.lock:
                    comp, version, k = self.comp, self.version, self.next_k
                    self.next_k += 1
                    self.sampler.rng = random.Random((self.seed << 32) + k)
                    batch = self.sampler.sample_batch(*comp)
                    seeds = [self.sampler.rng.getrandbits(32) for _ in range(len(batch.query_idx) + len(batch.gallery_idx))]
                paths_q = [self.records[i].path for i in batch.query_idx]
                paths_g = [self.records[i].path for i in batch.gallery_idx]
                imgs = list(self.pool.map(lambda ps: _load(ps[0], self.transform, ps[1]), zip(paths_q + paths_g, seeds)))
                item = _Item(version, k, batch, torch.stack(imgs[:len(paths_q)]), torch.stack(imgs[len(paths_q):]))
                while not self.stop.is_set():
                    try:
                        self.queue.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # surfaced in get()
            self.queue.put(exc)

    def get(self) -> _Item:
        while True:
            item = self.queue.get()
            if isinstance(item, BaseException):
                raise item
            with self.lock:
                if item.version == self.version and item.k == self.consumed:
                    self.consumed += 1
                    return item

    def close(self) -> None:
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)


class MinerTrainer:
    """Finetune ``model`` on ``dataset`` with MINER.

    Args:
        model: any ``nn.Module`` mapping images to embeddings (see ``embed_fn``).
        dataset: a :class:`miner_flow.data.ReIDDataset` (e.g. ``load_dataset``).
        config: :class:`MinerConfig`; ``MinerConfig.for_dataset(name)`` gives the recipe.
        embed_fn: ``(model, images, camera_ids) -> [B, D]``; defaults to ``model(images)``.
            Use it to pass camera labels or select an output of the model.
        train_transform, eval_transform: PIL -> tensor callables; defaults to
            :func:`miner_flow.transforms.default_transforms`, normalised with the model's
            ``pretrained_cfg`` mean / std when it has one (timm models), else ImageNet's, at
            ``config.image_size`` (the model must accept that input size).
    """

    def __init__(self, model: nn.Module, dataset: ReIDDataset, config: Optional[MinerConfig] = None,
                 embed_fn: Optional[EmbedFn] = None, train_transform: Optional[Callable] = None,
                 eval_transform: Optional[Callable] = None) -> None:
        self.model, self.dataset = model, dataset
        self.cfg = config or MinerConfig()
        self.embed_fn = embed_fn or _default_embed
        pre = next((m.pretrained_cfg for m in model.modules()            # timm models, also when wrapped
                    if isinstance(getattr(m, "pretrained_cfg", None), dict)), {})
        d_train, d_eval = default_transforms(pre.get("mean", IMAGENET_MEAN), pre.get("std", IMAGENET_STD),
                                             crop_p=self.cfg.crop_prob, flip_p=self.cfg.flip_prob,
                                             erase_p=self.cfg.erase_prob, size=tuple(self.cfg.image_size))
        self.train_tf, self.eval_tf = train_transform or d_train, eval_transform or d_eval
        self.device = torch.device(self.cfg.device)
        self.out = Path(self.cfg.output_dir)
        amp = self.cfg.amp
        if amp == "auto":
            amp = "fp16" if self.device.type == "cuda" else "none"
        if amp not in {"fp16", "bf16", "none"}:
            raise ValueError("amp must be 'auto', 'fp16', 'bf16' or 'none'")
        self.amp = amp

    # ----------------------------------------------------------------- embeds
    def _autocast(self):
        dtype = torch.float16 if self.amp == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=self.amp != "none")

    @torch.no_grad()
    def embed(self, records: Sequence[Record]) -> torch.Tensor:
        """Embeddings of ``records`` (eval mode, no augmentation), on CPU."""
        was_training = self.model.training
        self.model.to(self.device).eval()
        loader = DataLoader(_RecordDataset(records, self.eval_tf), batch_size=self.cfg.eval_batch_size,
                            shuffle=False, num_workers=self.cfg.num_workers)
        feats: List[torch.Tensor] = []
        for images, cams in loader:
            with self._autocast():
                f = self.embed_fn(self.model, images.to(self.device), cams.to(self.device))
            feats.append(f.float().cpu())
        self.model.train(was_training)
        return torch.cat(feats)

    def evaluate(self) -> Dict[str, Dict[str, float]]:
        """Metrics (percent) for every evaluation split of the dataset."""
        unique: Dict[str, Record] = {}
        for s in self.dataset.eval_splits:
            for r in list(s.query) + list(s.gallery):
                unique.setdefault(r.path, r)
        paths = list(unique)
        feats = self.embed([unique[p] for p in paths])
        row = {p: i for i, p in enumerate(paths)}
        results = {}
        for s in self.dataset.eval_splits:
            qf = feats[[row[r.path] for r in s.query]]
            gf = feats[[row[r.path] for r in s.gallery]]
            res = evaluate(qf, gf, s.query, s.gallery, s.protocol, s.gallery_draws, device=self.device)
            if s.gallery_draws and s.protocol != "single_shot":   # also single-shot (rank1_ss / mAP_ss)
                ss = evaluate(qf, gf, s.query, s.gallery, "single_shot", s.gallery_draws, device=self.device)
                res.update({f"{k}_ss": v for k, v in ss.items() if k != "num_queries"})
            results[s.name] = res
        return results

    # -------------------------------------------------------------- training
    def lr_at(self, epoch: int) -> float:
        """Learning rate of an epoch: linear warm-up from ``warmup_lr``, then a cosine from ``lr``
        (at the end of the warm-up) to ``final_lr_ratio * lr`` (after the last epoch)."""
        c = self.cfg
        if epoch < c.warmup_epochs:
            return c.warmup_lr + epoch * (c.lr - c.warmup_lr) / c.warmup_epochs
        lo = c.lr * c.final_lr_ratio
        if epoch >= c.epochs:
            return lo
        t = (epoch - c.warmup_epochs) / max(1, c.epochs - c.warmup_epochs)
        return lo + 0.5 * (c.lr - lo) * (1.0 + math.cos(math.pi * t))

    def _make_optimizer(self) -> torch.optim.Optimizer:
        c = self.cfg
        # no decay on biases, norm scales and embedding tables (the model's own ``no_weight_decay``,
        # e.g. timm's pos_embed / cls_token): decaying them pulls pretrained values towards zero
        skip = {f"{prefix}.{n}" if prefix else n
                for prefix, m in self.model.named_modules() if callable(getattr(m, "no_weight_decay", None))
                for n in m.no_weight_decay()}
        groups = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            decay = p.ndim > 1 and name not in skip
            groups.append({"params": [p], "mult": c.bias_lr_factor if "bias" in name else 1.0,
                           "lr": c.lr, "weight_decay": c.weight_decay if decay else 0.0})
        return torch.optim.SGD(groups, lr=c.lr, momentum=c.momentum)

    def _steps_per_epoch(self) -> int:
        c = self.cfg
        if c.epoch_length == "pids":
            return self.dataset.num_train_ids
        if c.epoch_length == "images":
            return max(1, len(self.dataset.train) // (c.init_m * c.init_n))
        raise ValueError("epoch_length must be 'images' or 'pids'")

    def fit(self) -> List[dict]:
        """Run the finetuning stage. Returns the evaluation history (epoch 0 = start model)."""
        c = self.cfg
        if c.select_metric not in {"rank1", "mAP", "sum"}:
            raise ValueError("select_metric must be 'rank1', 'mAP' or 'sum'")
        random.seed(c.seed); np.random.seed(c.seed); torch.manual_seed(c.seed)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(c), indent=2))

        self.model.to(self.device)
        records = self.dataset.train
        sampler = MinerSampler(records, c.neg_temperature, c.pos_temperature, c.split, c.cross_cam_bonus,
                               self.dataset.role_cams, c.seed)
        sampler.set_embeddings(self.embed(records))

        base = (c.init_m, c.init_n)
        controller = VarianceController(c.budget, base, c.ema_decay, c.update_interval, c.warmup_steps,
                                        c.min_m, c.min_n)
        optimizer = self._make_optimizer()
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp == "fp16" and self.device.type == "cuda")
        steps_per_epoch = self._steps_per_epoch()
        prefetch = _Prefetcher(sampler, records, self.train_tf, base, depth=c.prefetch, workers=c.num_workers,
                               seed=c.seed)
        log = open(self.out / "controller_log.jsonl", "w")
        history: List[dict] = []
        best, step = -1.0, 0

        def score_of(metrics: dict) -> float:
            m = metrics[self.dataset.eval_splits[0].name]
            return {"rank1": m["rank1"], "mAP": m["mAP"], "sum": m["rank1"] + m["mAP"]}[c.select_metric]

        try:
            history.append({"epoch": 0, "metrics": self.evaluate()})
            print(json.dumps(history[-1]), flush=True)
            best = score_of(history[-1]["metrics"])               # the start model can be the best
            torch.save(self.model.state_dict(), self.out / "best.pt")
            for epoch in range(c.epochs):
                lr = self.lr_at(epoch)
                for g in optimizer.param_groups:
                    g["lr"] = lr * g["mult"]
                self.model.train()
                loss_sum = 0.0
                for _ in range(steps_per_epoch):
                    item = prefetch.get()
                    loss_sum += self._step(item, optimizer, scaler, controller if c.adaptive else None)
                    step += 1
                    if c.adaptive and controller.due(step):
                        before = controller.current
                        info = controller.update()
                        if controller.current != before:
                            prefetch.set_composition(controller.current)
                        log.write(json.dumps({"step": step, "epoch": epoch + 1, **info}) + "\n")
                        log.flush()
                print(f"epoch {epoch + 1}/{c.epochs} lr={lr:.3g} loss={loss_sum / steps_per_epoch:.4f} "
                      f"<m,n>={controller.current}", flush=True)

                if c.refresh_epochs and (epoch + 1) % c.refresh_epochs == 0:
                    prefetch.set_embeddings(self.embed(records))

                if (epoch + 1) % c.eval_every == 0 or epoch + 1 == c.epochs:
                    metrics = self.evaluate()
                    history.append({"epoch": epoch + 1, "metrics": metrics})
                    print(json.dumps(history[-1]), flush=True)
                    if score_of(metrics) > best:
                        best = score_of(metrics)
                        torch.save(self.model.state_dict(), self.out / "best.pt")
            torch.save(self.model.state_dict(), self.out / "last.pt")
        finally:
            prefetch.close()
            log.close()
        (self.out / "history.json").write_text(json.dumps(history, indent=2))
        return history

    def _step(self, item: _Item, optimizer: torch.optim.Optimizer, scaler: "torch.amp.GradScaler",
              controller: Optional[VarianceController]) -> float:
        dev, b = self.device, item.batch
        records = self.dataset.train
        q_cam = torch.tensor([records[i].cam for i in b.query_idx], device=dev)
        g_cam = torch.tensor([records[i].cam for i in b.gallery_idx], device=dev)
        pid_q = torch.tensor(b.query_pid, device=dev)
        pid_g = torch.tensor(b.gallery_pid, device=dev)

        with self._autocast():
            fq = self.embed_fn(self.model, item.q_images.to(dev, non_blocking=True), q_cam)
            fg = self.embed_fn(self.model, item.g_images.to(dev, non_blocking=True), g_cam)
        zq, zg = F.normalize(fq.float(), dim=1), F.normalize(fg.float(), dim=1)
        zq.retain_grad(); zg.retain_grad()

        loss = miner_loss(zq, zg, pid_q, pid_g, self.cfg.tau)
        optimizer.zero_grad(set_to_none=True)
        scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        scaler.scale(loss).backward()
        if controller is not None:                     # grads of the loss w.r.t. the embeddings, unscaled
            controller.observe(estimate_traces(zq.grad / scale, zg.grad / scale, pid_q, pid_g))
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())

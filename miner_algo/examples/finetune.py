"""Finetune / evaluate a model with MINER on PRCC, LTCC or Celeb-Light.

    python examples/finetune.py --dataset prcc --root /data/PRCC/prcc \
        --model my_models:build --checkpoint start.pt --output runs/prcc
    python examples/finetune.py --dataset prcc --root /data/PRCC/prcc \
        --model my_models:build --checkpoint runs/prcc/best.pt --eval-only
    python examples/finetune.py --dataset prcc --root /data/PRCC/prcc \
        --model eva_clip:build --config configs/prcc.yml --output runs/prcc

``--model`` is ``module:function``; the function returns an ``nn.Module`` mapping images
``[B,3,H,W]`` (``image_size``, 224x224 by default) to embeddings ``[B,D]`` (see the README for models that need camera ids).
``--config`` is a YAML file of ``MinerConfig`` fields applied on top of the dataset recipe
(``--output`` / ``--device`` still win), so hyper-parameters change without code changes.
"""
import argparse
import dataclasses
import importlib

import torch

from miner_flow import MinerConfig, MinerTrainer, load_dataset

# config keys of earlier versions, accepted with a note so old YAML files still run
_REMOVED = {"weight_decay_bias": "biases, norms and embedding tables now get no weight decay"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["prcc", "ltcc", "celeb_light"])
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True, help="module:function returning the model")
    p.add_argument("--checkpoint", help="state dict to start from (or to evaluate)")
    p.add_argument("--output", default="runs/miner")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--paper-schedule", choices=["differ", "eva_clip"],
                   help="use the schedule listed in the paper text instead of the default recipe")
    p.add_argument("--config", help="YAML file of MinerConfig fields to override")
    p.add_argument("--seed", type=int, help="overrides the config seed")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    module, func = args.model.split(":")
    model = getattr(importlib.import_module(module), func)()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))

    overrides = {}
    if args.config:
        import yaml
        with open(args.config) as f:
            overrides = yaml.safe_load(f) or {}
        for key in set(overrides) & set(_REMOVED):
            print(f"ignoring {key!r} in {args.config}: {_REMOVED[key]}")
            del overrides[key]
        unknown = set(overrides) - {f.name for f in dataclasses.fields(MinerConfig)}
        if unknown:
            raise SystemExit(f"unknown keys in {args.config}: {sorted(unknown)}")
    overrides.update(output_dir=args.output, device=args.device)
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = (MinerConfig.paper(args.dataset, args.paper_schedule, **overrides) if args.paper_schedule
           else MinerConfig.for_dataset(args.dataset, **overrides))
    trainer = MinerTrainer(model, load_dataset(args.dataset, args.root), cfg)
    if args.eval_only:
        print(trainer.evaluate())
    else:
        trainer.fit()


if __name__ == "__main__":
    main()

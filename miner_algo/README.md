# MINER Algo

Minimal implementation of **MINER: Modeling Inter- and Intra-Person Variance for
Reidentification** (Nir, Strugo, Shamir; WACV 2027) for **PRCC, LTCC and Celeb-Light**.
MINER finetunes a pretrained person re-ID embedding model for clothes-changing re-ID with

1. **soft hard-mining**: identities per batch drawn in proportion to centroid similarity
   (hard negatives) and, per identity, a pair of dissimilar views drawn in proportion to
   `(1 - cos)^T` (hard positives), query and gallery side never sharing an image;
2. a **block-diagonal multi-positive contrastive loss** over the query/gallery halves of each batch;
3. a **variance controller** that splits a fixed image budget `B` between the number of
   identities `m` and the images per identity and side `n` (`2 m n <= B`), from online estimates of the
   inter- and intra-person gradient variance: `n* = sqrt(B trΣ_W / (4 trΣ_B))`, `m* = B / (2 n*)`.

It is model-agnostic: pass any `nn.Module` that maps images to embeddings.

## How it works

```mermaid
flowchart TD
    START([Pretrained re-ID model]) --> EMB

    subgraph MEM["Memory — refreshed every epoch"]
        EMB["Embed the training set<br/>image embeddings and identity centroids"]
    end

    subgraph MINE["1 · Soft hard-mining  (sampling.py, mining.py)"]
        direction TB
        NEG["Anchor identity uniform<br/>then m−1 more ~ softmax of centroid cosine / T_neg<br/><i>look-alike identities → hard negatives</i>"]
        POS["Per identity, one image pair ~ (1 − cos)^T_pos<br/><i>dissimilar views of the same person → hard positives</i>"]
        SIDES["n query images + n gallery images per identity<br/>the two sides never share an image"]
        NEG --> POS --> SIDES
    end

    subgraph LEARN["2 · Block-diagonal contrastive loss  (loss.py)"]
        direction TB
        FWD["Model embeds both sides → z_q, z_g  l2-normalised"]
        SIM["Similarity matrix S = z_q · z_gᵀ / τ<br/>positives = same-identity blocks, everything else is a negative"]
        LOSS["Symmetric multi-positive loss  q→g and g→q"]
        FWD --> SIM --> LOSS
    end

    subgraph CTRL["3 · Variance controller  (controller.py)"]
        direction TB
        TR["Gradients of the loss at z_q, z_g<br/>one-way ANOVA per identity:<br/>tr Σ_W within-person, tr Σ_B between-person"]
        EMAv["EMA of both traces, every step"]
        OPT["Every T steps:<br/>n* = √(B · trΣ_W / 4 trΣ_B),  m* = B / 2n*<br/>round to integer ⟨m, n⟩ with 2·m·n ≤ B"]
        TR --> EMAv --> OPT
    end

    EMB --> NEG
    SIDES --> FWD
    LOSS -->|"one backward pass"| UPD["SGD step on the model"]
    LOSS -.->|"retained embedding gradients"| TR
    OPT -->|"new ⟨m, n⟩"| NEG
    UPD -->|"next step"| NEG
    UPD -->|"end of epoch"| EMB
    UPD -->|"each epoch"| EVAL["Evaluate  PRCC · LTCC · Celeb-L<br/>keep best rank-1 + mAP"]

    classDef idea fill:#eef6ff,stroke:#3b82f6,color:#111;
    classDef mem fill:#f3f4f6,stroke:#6b7280,color:#111;
    class NEG,POS,TR,OPT idea;
    class EMB mem;
```

More identities lower the between-person variance (`trΣ_B / m`), more images per identity lower the
within-person variance (`trΣ_W / 2n`); the controller keeps the budget `B` fixed and moves it to whichever term is larger.

```
miner_flow/
  mining.py      soft hard negatives / positives, disjoint query-gallery sides
  sampling.py    MinerSampler: batches from centroids + image embeddings (splits: two_crops, camera_role)
  loss.py        block-diagonal multi-positive contrastive loss
  controller.py  variance traces (one-way ANOVA), integer <m, n>, EMA controller
  trainer.py     MinerTrainer: training loop, centroid refresh, LR schedule, evaluation, checkpoints
  eval.py        CMC / mAP protocols     data/  PRCC, LTCC, Celeb-Light loaders     config.py  recipe
```

## Install

```bash
pip install -e .            # pip install -e ".[test]" && pytest   to run the tests
```

Install the [PyTorch build matching your CUDA version](https://pytorch.org/get-started/locally/) first.

## Usage

```python
import torch
from miner_flow import MinerConfig, MinerTrainer, load_dataset

model = build_my_model()          # any nn.Module: images [B,3,H,W] -> embeddings [B,D] (H x W = image_size, 224x224 by default)
model.load_state_dict(torch.load("pretrained.pt"))

dataset = load_dataset("prcc", "/data/PRCC/prcc")                 # or "ltcc", "celeb_light"
cfg = MinerConfig.for_dataset("prcc", output_dir="runs/prcc")     # the recipe of that dataset
history = MinerTrainer(model, dataset, cfg).fit()                 # saves best.pt / last.pt
```

`examples/finetune.py` wraps this as a command line (`--eval-only` evaluates a checkpoint).

If your model needs camera ids or returns more than the embedding, pass an `embed_fn`; it is called
in both train and eval mode, so it must return the embedding tensor in both, e.g.
`embed_fn=lambda model, images, cams: (lambda o: o[1][0] if isinstance(o, tuple) else o)(model(images, cam_label=cams))`.

## Evaluation only

```python
model.load_state_dict(torch.load("runs/prcc/best.pt", map_location="cpu"))   # or the starting checkpoint
print(MinerTrainer(model, dataset, MinerConfig.for_dataset("prcc", device="cuda")).evaluate())
# {"cc": {"rank1": ..., "mAP": ...}, "sc": {...}}      percent
```

Run it once on the starting checkpoint for the baseline (`fit()` also records it as epoch 0), then on
`best.pt` / `last.pt`. Metrics are percentages (73.9 = 73.9%); ranking is by squared Euclidean distance of
l2-normalised features.

## Datasets

| name | `root` | training split | evaluation |
|---|---|---|---|
| `prcc` | folder with `rgb/` | `camera_role`: query side from camera C (changed outfit), gallery side from cameras A/B | `cc` (C→A), `sc` (B→A), whole gallery; single-shot (one gallery image per identity, mean of 10 draws) as `rank1_ss` / `mAP_ss` |
| `ltcc` | folder with `train/ query/ test/` | `two_crops` + cross-camera bonus 2 | `cc` (same-camera and same-clothes gallery items dropped), `general` (same-camera dropped) |
| `celeb_light` | folder with `train/ query/ gallery/` | `two_crops` (the data has no usable camera or outfit labels) | `cc`, whole gallery scored |

Add a dataset by returning a `ReIDDataset` (training records, evaluation splits).

## Recipe (`MinerConfig` defaults)

| | value | | value |
|---|---|---|---|
| budget `B_max` | 174 | `tau` | 0.1 |
| controller | EMA 0.01 per step, new `<m, n>` every 100 steps after a 50-step warm-up, minimum 2 identities and 2 images per side | optimizer | SGD, momentum 0.9, weight decay 0.05 (none on biases, norms, pos/cls embeddings), bias lr x2 |
| `neg_temperature` | 0.1 (softmax over centroid cosine) | epochs / `lr` | 60 / 5e-6 |
| `pos_temperature` | 4.0 (`(1-cos)^4`) | schedule | 10 linear warm-up epochs from 7.8e-7, then cosine from lr to 0.1·lr (`lr_at`) |
| centroids | every epoch re-embed the training set with the current model | mixed precision | fp16 + `GradScaler` on CUDA (gradients are unscaled before the variance estimate) |
| base composition `<m, n>` | PRCC 8×4, LTCC 8×2, Celeb 7×4 (used until the first controller update) | steps per epoch | PRCC / LTCC: number of identities; Celeb: `len(train) / (m n)` |

`MinerConfig.paper(name, "differ" | "eva_clip")` swaps in the schedule listed in the paper text
(controller every 20 steps with EMA 0.025, no warm-up, weight decay 0.01, 1 warm-up epoch; 20 epochs at lr 2e-7
from a re-ID pretrained model, 30 epochs at lr 1e-6 from EVA-CLIP). Images are 224×224 by default
(`image_size` = (height, width), e.g. `[448, 224]` in `configs/ltcc.yml` with `--model eva_clip:build_448`), normalised with the
model's pretraining statistics when it declares them (timm `pretrained_cfg`), else ImageNet's
(`default_transforms`: random crop, flip, random erasing, seeded per image).

The sampler mines *image pairs* with `(1 - cos)^T`; the paper text describes the same idea at the
level of outfit centroids. Check which of the two settings reproduces each table on your hardware before
quoting numbers.

## Outputs

`output_dir/` receives `config.json`, `controller_log.jsonl` (one line per controller update: `<m, n>`,
variance traces, continuous optimum), `history.json`, `best.pt` (best `select_metric`, default rank-1 + mAP, on
the first evaluation split) and `last.pt`.

## Tests

`pytest` runs on CPU in seconds (toy encoder, fake datasets on disk). The controller projection, variance
estimator, loss and CMC/mAP code were also checked against recorded outputs of the original research
implementation (31, 27, 9 and 15 cases). Full-scale reproduction needs GPUs, the datasets and the
starting checkpoints.

## License

Apache-2.0, see `LICENSE` and `NOTICE`.

## Citation

```bibtex
@inproceedings{nir2027miner,
  title     = {MINER: Modeling Inter- and Intra-Person Variance for Reidentification},
  author    = {Nir, Oron and Strugo, Eliyahu and Shamir, Ariel},
  booktitle = {Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

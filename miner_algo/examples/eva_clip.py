"""EVA-CLIP starting model: ``--model eva_clip:build`` (needs ``pip install timm``).

EVA02-L/14 image tower (merged2b), embedding = final-LayerNorm CLS token, 1024-D, no CLIP
projection. Use with ``--paper-schedule eva_clip``. ``build_448`` is the 448x224 variant.
"""
import timm


def build():
    return timm.create_model("eva02_large_patch14_clip_224.merged2b", pretrained=True, num_classes=0)


def build_448():
    """The same model at 448x224 (H x W; ``--model eva_clip:build_448``), for configs with
    ``image_size: [448, 224]`` (e.g. ``configs/ltcc.yml``). timm resamples the position embeddings
    to the 32x16 patch grid, keeping the 2:1 aspect ratio of person crops. Gradient checkpointing
    is on: it changes memory, not results (``budget`` 174 fits a 48 GB GPU at this size)."""
    model = timm.create_model("eva02_large_patch14_clip_224.merged2b", pretrained=True, num_classes=0,
                              img_size=(448, 224))
    model.set_grad_checkpointing(True)
    return model

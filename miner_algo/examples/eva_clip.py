"""EVA-CLIP starting model: ``--model eva_clip:build`` (needs ``pip install timm``).

EVA02-L/14 image tower (merged2b), embedding = final-LayerNorm CLS token, 1024-D, no CLIP
projection. Use with ``--paper-schedule eva_clip``.
"""
import timm


def build():
    return timm.create_model("eva02_large_patch14_clip_224.merged2b", pretrained=True, num_classes=0)

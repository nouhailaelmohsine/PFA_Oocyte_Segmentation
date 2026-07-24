"""
segformer.py
============
Modèle SegFormer pour la segmentation d'ovocytes.
"""

from transformers import SegformerForSemanticSegmentation
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegFormerWrapper(nn.Module):

    def __init__(self, num_classes=5, model_name="nvidia/mit-b2"):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x):
        outputs = self.model(pixel_values=x)
        logits = outputs.logits  # (B, num_classes, H/4, W/4)
        # Upsample vers la taille originale
        logits = F.interpolate(
            logits,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return logits


def get_segformer(num_classes=5, model_name="nvidia/mit-b2"):
    return SegFormerWrapper(num_classes=num_classes, model_name=model_name)

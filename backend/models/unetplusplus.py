"""
unetplusplus.py
==========================

Implémentation du modèle UNet++
à l'aide de segmentation_models_pytorch.
"""

import segmentation_models_pytorch as smp
import torch.nn as nn


class UNetPlusPlus(nn.Module):
    """
    Wrapper du modèle UNet++.
    """

    def __init__(
        self,
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=5,
    ):
        super().__init__()

        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )

    def forward(self, x):
        return self.model(x)
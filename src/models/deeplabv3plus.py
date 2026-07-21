"""
deeplabv3plus.py
================
Modèle DeepLabV3+ pour la segmentation d'ovocytes.
"""

import segmentation_models_pytorch as smp


def get_deeplabv3plus(num_classes=5, encoder="resnet50", pretrained=True):
    model = smp.DeepLabV3Plus(
        encoder_name    = "resnet50",    # backbone plus puissant que resnet34
        encoder_weights = "imagenet" if pretrained else None,
        in_channels     = 3,
        classes         = num_classes,
        encoder_output_stride = 16, 
    )
    return model

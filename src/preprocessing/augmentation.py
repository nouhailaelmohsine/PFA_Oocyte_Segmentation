"""
augmentation.py
================
Pipelines d'augmentation de données (Albumentations) pour l'entraînement
et la validation. Image + masque sont transformés ensemble (même géométrie).
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.preprocessing.normalize import IMAGENET_MEAN, IMAGENET_STD


def get_train_transform(image_size=512):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5
            ),
            A.RandomScale(scale_limit=0.15, p=0.3),  # zoom avant/arrière
            A.Resize(image_size, image_size),  # re-fixe la taille après le zoom
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),  # bruit gaussien
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transform(image_size=512):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

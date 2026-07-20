"""
augmentation.py
==========================
Data augmentation pour la segmentation des ovocytes
Compatible Albumentations 2.0.8
"""

import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 512


def get_train_transform():

    return A.Compose([

        # 1. Resize
        A.Resize(IMG_SIZE, IMG_SIZE),

        # 2. Horizontal Flip
        A.HorizontalFlip(p=0.5),

        # 3. Vertical Flip
        A.VerticalFlip(p=0.5),

        # 4. Rotation 90°
        A.RandomRotate90(p=0.3),

        # 5. Rotation + Zoom + Translation
        A.Affine(
            scale=(0.90, 1.10),
            translate_percent=(-0.05, 0.05),
            rotate=(-30, 30),
            shear=(-5, 5),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            p=0.5,
        ),

        # 6. Brightness & Contrast
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.5,
        ),

        # 7. Gamma
        A.RandomGamma(
            gamma_limit=(90, 110),
            p=0.3,
        ),

        # 8. CLAHE
        A.CLAHE(
            clip_limit=2.0,
            tile_grid_size=(8, 8),
            p=0.3,
        ),

        # 9. Blur
        A.GaussianBlur(
            blur_limit=(3, 5),
            sigma_limit=(0.5, 1.5),
            p=0.3,
        ),

        # 10. Noise
        A.OneOf(
            [
                A.GaussNoise(
                    std_range=(0.02, 0.05),
                    p=1.0,
                ),
                A.MultiplicativeNoise(
                    multiplier=(0.95, 1.05),
                    p=1.0,
                ),
            ],
            p=0.4,
        ),

        # Normalisation
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),

        ToTensorV2(),
    ])


def get_val_transform():

    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),

        ToTensorV2(),
    ])


def get_test_transform():
    return get_val_transform()
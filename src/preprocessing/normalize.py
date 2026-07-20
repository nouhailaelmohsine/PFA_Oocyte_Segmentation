"""
normalize.py
============
Calcule et applique la normalisation (moyenne / écart-type) sur le dataset.
"""

from pathlib import Path

import numpy as np
from PIL import Image

# Valeurs par défaut ImageNet (utile si on utilise des backbones pré-entraînés)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def compute_dataset_stats(images_dir):
    """Calcule la moyenne et l'écart-type (par canal) sur toutes les images d'un dossier."""
    images_dir = Path(images_dir)
    pixel_sum = np.zeros(3)
    pixel_sq_sum = np.zeros(3)
    n_pixels = 0

    for img_path in images_dir.glob("*.*"):
        img = np.array(Image.open(img_path).convert("RGB")).astype(np.float64) / 255.0
        pixel_sum += img.sum(axis=(0, 1))
        pixel_sq_sum += (img ** 2).sum(axis=(0, 1))
        n_pixels += img.shape[0] * img.shape[1]

    mean = pixel_sum / n_pixels
    std = np.sqrt(pixel_sq_sum / n_pixels - mean ** 2)
    return mean, std


def normalize_image(image: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """image : array HxWx3 en float [0,1]"""
    return (image - mean) / std


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Calcule mean/std du dataset")
    parser.add_argument("--images_dir", required=True)
    args = parser.parse_args()

    mean, std = compute_dataset_stats(args.images_dir)
    print(f"Mean: {mean}")
    print(f"Std:  {std}")

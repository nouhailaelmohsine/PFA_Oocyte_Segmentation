"""
test_augmentation.py
====================

Test du pipeline d'augmentation.

Affiche :
- Image originale
- Masque original
- Image augmentée
- Masque augmenté

"""

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from augmentation import get_train_transform


# -------------------------------------------------------
# Dossiers
# -------------------------------------------------------

IMAGE_DIR = Path("data/processed/train/images")
MASK_DIR = Path("data/processed/train/masks")


# -------------------------------------------------------
# Choisir une image au hasard
# -------------------------------------------------------

image_path = random.choice(list(IMAGE_DIR.glob("*.png")))

mask_path = MASK_DIR / image_path.name


# -------------------------------------------------------
# Lecture
# -------------------------------------------------------

image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)


# -------------------------------------------------------
# Augmentation
# -------------------------------------------------------

transform = get_train_transform()

augmented = transform(image=image, mask=mask)

aug_image = augmented["image"]
aug_mask = augmented["mask"]


# -------------------------------------------------------
# Tensor -> numpy
# -------------------------------------------------------

aug_image = aug_image.permute(1, 2, 0).numpy()

mean = np.array([0.485,0.456,0.406])
std = np.array([0.229,0.224,0.225])

aug_image = std * aug_image + mean
aug_image = np.clip(aug_image,0,1)

aug_mask = aug_mask.numpy()
print("Original classes :", np.unique(mask))
print("Augmented classes:", np.unique(aug_mask))

# -------------------------------------------------------
# Affichage
# -------------------------------------------------------

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(mask,cmap="jet")
plt.title("Original Mask")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(aug_image)
plt.title("Augmented Image")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(aug_mask,cmap="jet")
plt.title("Augmented Mask")
plt.axis("off")

plt.tight_layout()

plt.show()
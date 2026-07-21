"""
dataset.py
==========================

PyTorch Dataset pour la segmentation multiclasses des ovocytes.

Structure attendue :


"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class OocyteDataset(Dataset):
    """
    Dataset PyTorch pour la segmentation multiclasses.
    """

    def __init__(self, image_dir, mask_dir, transform=None):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.transform = transform

        self.images = sorted(self.image_dir.glob("*.png"))

        if len(self.images) == 0:
            raise RuntimeError(f"Aucune image trouvée dans {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        # -------------------------
        # Chemin du masque
        # -------------------------

        # Cas 1 : même nom que l'image
        mask_path = self.mask_dir / image_path.name

        # Cas 2 : suffixe "_mask"
        if not mask_path.exists():
           mask_name = image_path.stem + "_mask" + image_path.suffix
           mask_path = self.mask_dir / mask_name

        # -------------------------
        # Lecture image
        # -------------------------

        image = cv2.imread(str(image_path))

        if image is None:
           raise RuntimeError(f"Impossible de lire {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # -------------------------
        # Lecture masque
        # -------------------------

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise RuntimeError(
               f"Impossible de lire le masque pour l'image {image_path.name}. "
               f"Chemin essayé : {mask_path}"
           )

        # -------------------------
        # Augmentation
        # -------------------------

        if self.transform is not None:

           augmented = self.transform(
              image=image,
              mask=mask
           )

           image = augmented["image"]
           mask = augmented["mask"]

        else:

           image = torch.from_numpy(
              image.transpose(2, 0, 1)
           ).float() / 255.0

           mask = torch.from_numpy(mask)

        # -------------------------
        # Type du masque
        # -------------------------

        mask = mask.long()

        return image, mask
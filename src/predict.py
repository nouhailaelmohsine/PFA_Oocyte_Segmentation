"""
predict.py
=================================

Visualisation des prédictions du modèle UNet++.

Affiche :
- Image originale
- Ground Truth
- Prediction

Enregistre également les figures dans le dossier predictions/.
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.unetplusplus import UNetPlusPlus
from utils.dataloader import create_dataloaders
 
# =====================================================
# Dossier de sortie
# =====================================================

import shutil


OUTPUT_DIR = Path("predictions")

# Supprimer complètement le dossier s'il existe
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

# Le recréer vide
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# Device
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device : {device}")

# =====================================================
# Paramètres
# =====================================================

DATA_DIR = "data/processed"

BATCH_SIZE = 1

NUM_WORKERS = 2

NUM_CLASSES = 5

CHECKPOINT = "checkpoints/best_unetpp.pth"

N_IMAGES = 5

# =====================================================
# Chargement des données
# =====================================================

_, _, test_loader = create_dataloaders(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

# =====================================================
# Chargement du modèle
# =====================================================

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
)

model.load_state_dict(checkpoint["model_state_dict"])

model.to(device)

model.eval()

print("Best model loaded successfully.")

# =====================================================
# Couleurs des classes
# =====================================================

COLORS = np.array(
    [
        [0, 0, 0],          # Background
        [255, 0, 0],        # Cytoplasme
        [0, 255, 0],        # Zona Pellucida
        [0, 0, 255],        # Périvitellin
        [255, 255, 0],      # Polar Body
    ],
    dtype=np.uint8,
)

MEAN = np.array([0.485, 0.456, 0.406])

STD = np.array([0.229, 0.224, 0.225])


# =====================================================
# Décodage des masques
# =====================================================

def decode_mask(mask):
    return COLORS[mask]


# =====================================================
# Dice Score
# =====================================================

def dice_score(gt, pred):

    gt = gt.flatten()

    pred = pred.flatten()

    intersection = np.sum(gt == pred)

    return intersection / len(gt)


# =====================================================
# Prédictions
# =====================================================

indices = random.sample(
    range(len(test_loader.dataset)),
    N_IMAGES,
)

with torch.no_grad():

    for i, idx in enumerate(indices):

        image, mask = test_loader.dataset[idx]

        input_tensor = image.unsqueeze(0).to(device)

        output = model(input_tensor)

        prediction = torch.argmax(
            output,
            dim=1,
        ).squeeze().cpu().numpy()

        # ------------------------------------
        # Image originale
        # ------------------------------------

        image = image.permute(1, 2, 0).cpu().numpy()

        image = image * STD + MEAN

        image = np.clip(image, 0, 1)

        # ------------------------------------
        # Masques
        # ------------------------------------

        gt = mask.cpu().numpy()

        dice = dice_score(gt, prediction)

        gt_color = decode_mask(gt)

        pred_color = decode_mask(prediction)

        # ------------------------------------
        # Affichage
        # ------------------------------------

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5),
        )

        axes[0].imshow(image)
        axes[0].set_title("Original Image", fontsize=13)
        axes[0].axis("off")

        axes[1].imshow(gt_color)
        axes[1].set_title("Ground Truth", fontsize=13)
        axes[1].axis("off")

        axes[2].imshow(pred_color)
        axes[2].set_title(
            f"Prediction\nDice = {dice:.4f}",
            fontsize=13,
        )
        axes[2].axis("off")

        plt.suptitle(
            f"Test Image #{idx}",
            fontsize=16,
            fontweight="bold",
        )

        plt.tight_layout()

        # ------------------------------------
        # Sauvegarde
        # ------------------------------------

        save_path = OUTPUT_DIR / f"prediction_{i+1}.png"

        plt.savefig(
            save_path,
            dpi=600,
            bbox_inches="tight",
        )

        # Affichage dans Colab

        plt.show()

        plt.close()

print("\n========================================")
print("Prediction finished successfully.")
print(f"Images saved in : {OUTPUT_DIR.resolve()}")
print("========================================")
"""
predict.py
==========
Fonction de prédiction réutilisable pour DeepLabV3+.
Utilisée par l'interface médicale et les scripts d'évaluation.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np
from PIL import Image
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.deeplabv3plus import get_deeplabv3plus

# ── Couleurs pour visualisation ───────────────────────────────────
COLORS = {
    0: [30,  30,  30],   # fond
    1: [100, 149, 237],  # OOP  → bleu
    2: [255, 215,   0],  # PVS  → jaune
    3: [255, 100,   0],  # ZP   → orange
    4: [180,   0, 255],  # PBI  → violet
}

CLASS_NAMES = {
    0: "Fond",
    1: "OOP (Ooplasme)",
    2: "PVS (Espace Périvitellin)",
    3: "ZP (Zona Pellucida)",
    4: "PBI (Corps Polaire)",
}

# ── Charger le modèle ─────────────────────────────────────────────
def load_model(model_path, num_classes=5, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_deeplabv3plus(num_classes=num_classes)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model = model.to(device)
    print(f"✅ Modèle chargé : {model_path}")
    return model, device

# ── Prédiction ────────────────────────────────────────────────────
def predict(image_path, model, device, image_size=512):
    """
    Prédit le masque de segmentation pour une image.

    Args:
        image_path : chemin vers l'image
        model      : modèle DeepLabV3+ chargé
        device     : "cuda" ou "cpu"
        image_size : taille de l'image (512 par défaut)

    Returns:
        mask_pred  : masque prédit (numpy array HxW, valeurs 0-4)
        mask_color : masque coloré RGB (numpy array HxWx3)
        stats      : dictionnaire avec % pixels par classe
    """

    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std =(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # Charger et transformer l'image
    image = np.array(Image.open(image_path).convert("RGB"))
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)

    # Prédiction
    with torch.no_grad():
        output    = model(tensor)
        mask_pred = output.argmax(dim=1).squeeze().cpu().numpy()

    # Masque coloré
    mask_color = np.zeros((*mask_pred.shape, 3), dtype=np.uint8)
    for val, color in COLORS.items():
        mask_color[mask_pred == val] = color

    # Statistiques
    stats = {}
    total = mask_pred.size
    for val, name in CLASS_NAMES.items():
        pixels = int(np.sum(mask_pred == val))
        stats[name] = {
            "pixels"     : pixels,
            "percentage" : round(pixels / total * 100, 2)
        }

    return mask_pred, mask_color, stats

# ── Utilisation directe ───────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import argparse

    parser = argparse.ArgumentParser(description="Prédiction DeepLabV3+")
    parser.add_argument("--image",  required=True, help="Chemin vers l'image")
    parser.add_argument("--model",  default="outputs/checkpoints/best_deeplabv3plus.pth")
    parser.add_argument("--output", default="outputs/predictions/result.png")
    args = parser.parse_args()

    # Charger modèle
    model, device = load_model(args.model)

    # Prédire
    image     = np.array(Image.open(args.image).convert("RGB"))
    mask_pred, mask_color, stats = predict(args.image, model, device)

    # Afficher statistiques
    print("\nZones détectées :")
    for name, info in stats.items():
        print(f"  {name} : {info['pixels']} pixels ({info['percentage']}%)")

    # Visualiser
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image);                   axes[0].set_title("Image originale"); axes[0].axis("off")
    axes[1].imshow(mask_color);              axes[1].set_title("Masque prédit");   axes[1].axis("off")
    axes[2].imshow(image)
    axes[2].imshow(mask_color, alpha=0.5);  axes[2].set_title("Superposition");   axes[2].axis("off")

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    plt.show()
    print(f"\n✅ Résultat sauvegardé : {args.output}")
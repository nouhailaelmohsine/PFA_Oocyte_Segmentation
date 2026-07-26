"""
predict.py
==========
Fonction de prédiction réutilisable pour DeepLabV3+ et SegFormer.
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

# ── Couleurs pour visualisation ───────────────────────────────────
COLORS = {
    0: [30,  30,  30],    # fond
    1: [255,   0,   0],   # OOP  → rouge
    2: [0,   255,   0],   # PVS  → vert
    3: [0,     0, 255],   # ZP   → bleu
    4: [255, 255,   0],   # PBI  → jaune
}

CLASS_NAMES = {
    0: "Fond",
    1: "OOP (Ooplasme)",
    2: "PVS (Espace Périvitellin)",
    3: "ZP (Zona Pellucida)",
    4: "PBI (Corps Polaire)",
}

# ── Charger le modèle ─────────────────────────────────────────────
def load_model(model_path, model_type="deeplabv3", num_classes=5, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_type == "segformer":
        from src.models.segformer import get_segformer
        model = get_segformer(num_classes=num_classes)
    else:
        from src.models.deeplabv3plus import get_deeplabv3plus
        model = get_deeplabv3plus(num_classes=num_classes)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model = model.to(device)
    print(f"✅ Modèle chargé : {model_path} (type: {model_type})")
    return model, device

# ── Prédiction ────────────────────────────────────────────────────
def predict(image_path, model, device, image_size=512):
    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std =(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    image = np.array(Image.open(image_path).convert("RGB"))
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output    = model(tensor)
        mask_pred = output.argmax(dim=1).squeeze().cpu().numpy()

    mask_color = np.zeros((*mask_pred.shape, 3), dtype=np.uint8)
    for val, color in COLORS.items():
        mask_color[mask_pred == val] = color

    stats = {}
    total = mask_pred.size
    for val, name in CLASS_NAMES.items():
        pixels = int(np.sum(mask_pred == val))
        stats[name] = {
            "pixels"     : pixels,
            "percentage" : round(pixels / total * 100, 2)
        }

    return mask_pred, mask_color, stats

# ── Dice Score ────────────────────────────────────────────────────
def compute_dice(pred, true, num_classes=5):
    scores = []
    for c in range(1, num_classes):  # ignore fond (classe 0)
        pred_c = (pred == c).astype(float)
        true_c = (true == c).astype(float)
        intersection = (pred_c * true_c).sum()
        union = pred_c.sum() + true_c.sum()
        if union == 0:
            scores.append(1.0)
        else:
            scores.append(2 * intersection / union)
    return round(float(np.mean(scores)), 4)

# ── Utilisation directe ───────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import argparse

    parser = argparse.ArgumentParser(description="Prédiction segmentation ovocytes")
    parser.add_argument("--image",      required=True,  help="Chemin vers l'image")
    parser.add_argument("--mask",       required=True,  help="Chemin vers le vrai masque (ground truth)")
    parser.add_argument("--model",      default="outputs/checkpoints/best_deeplabv3plus.pth")
    parser.add_argument("--model_type", default="deeplabv3", choices=["deeplabv3", "segformer"],
                        help="Type de modèle : deeplabv3 ou segformer")
    parser.add_argument("--output",     default="outputs/predictions/result.png")
    args = parser.parse_args()

    # Charger modèle
    model, device = load_model(args.model, model_type=args.model_type)

    # Prédire
    image = np.array(Image.open(args.image).convert("RGB"))
    mask_pred, mask_color_pred, stats = predict(args.image, model, device)

    # Charger le vrai masque
    true_mask_raw = Image.open(args.mask).convert("L").resize(
        (mask_pred.shape[1], mask_pred.shape[0]), Image.NEAREST
    )
    true_mask = np.array(true_mask_raw)

    mask_color_true = np.zeros((*true_mask.shape, 3), dtype=np.uint8)
    for val, color in COLORS.items():
        mask_color_true[true_mask == val] = color

    # Calculer Dice Score
    dice = compute_dice(mask_pred, true_mask)

    # Afficher statistiques
    print("\nZones détectées (prédiction) :")
    for name, info in stats.items():
        print(f"  {name} : {info['pixels']} pixels ({info['percentage']}%)")
    print(f"\nDice Score : {dice}")

    # Visualiser — 3 images
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Segmentation {args.model_type.upper()}", fontsize=14, fontweight="bold")

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(mask_color_true)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(mask_color_pred)
    axes[2].set_title(f"Prediction\nDice = {dice}", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✅ Résultat sauvegardé : {args.output}")
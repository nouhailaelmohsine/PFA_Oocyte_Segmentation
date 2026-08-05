"""
predict.py
=================================
Visualisation des prédictions du modèle UNet++.
"""

import argparse
import random
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from models.unetplusplus import UNetPlusPlus
from utils.dataloader import create_dataloaders
from morphometrics import compute_morphometrics, print_morphometrics

# =====================================================
# Arguments
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Chemin vers l'image spécifique")
parser.add_argument("--mask",  type=str, default=None, help="Chemin vers le masque spécifique")
parser.add_argument("--n",     type=int, default=5,    help="Nombre d'images aléatoires")
args = parser.parse_args()

# =====================================================
# Dossier de sortie
# =====================================================

OUTPUT_DIR = Path("predictions")
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# Device
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

# =====================================================
# Paramètres
# =====================================================

DATA_DIR      = "data/processed"
BATCH_SIZE    = 1
NUM_WORKERS   = 2
NUM_CLASSES   = 5
CHECKPOINT    = "outputs/checkpoints/best_unetpp.pth"
PIXEL_SIZE_UM = None

# =====================================================
# Couleurs et classes
# =====================================================

COLORS = np.array([
    [0,   0,   0  ],   # Background
    [255, 0,   0  ],   # Cytoplasme
    [0,   255, 0  ],   # Zona Pellucida
    [0,   0,   255],   # Périvitellin
    [255, 255, 0  ],   # Polar Body
], dtype=np.uint8)

CLASS_NAMES = {
    0: "Fond",
    1: "Cytoplasme (Ooplasme)",
    2: "ZP (Zona Pellucida)",
    3: "PVS (Espace Périvitellin)",
    4: "Corps Polaire",
}

CLASS_MAP = {
    "ooplasme":       1,
    "zone_pellucide": 2,
    "perivitellin":   3,
    "corps_polaire":  4,
}

MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])

# =====================================================
# Chargement du modèle
# =====================================================

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
)
checkpoint = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
print("Best model loaded successfully.")

# =====================================================
# Fonctions utilitaires
# =====================================================

def decode_mask(mask):
    return COLORS[mask]

def dice_score(gt, pred):
    gt   = gt.flatten()
    pred = pred.flatten()
    intersection = np.sum(gt == pred)
    return intersection / len(gt)

def compute_class_stats(mask_pred, class_names):
    stats = {}
    total = mask_pred.size
    for val, name in class_names.items():
        pixels = int(np.sum(mask_pred == val))
        stats[name] = {
            "pixels":     pixels,
            "percentage": round(pixels / total * 100, 2),
        }
    return stats

def process_and_display(image_np, mask_np, idx, i):
    """Prédit, affiche et sauvegarde pour une image donnée."""

    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=MEAN.tolist(), std=STD.tolist()),
        ToTensorV2(),
    ])

    transformed = transform(image=image_np)
    input_tensor = transformed["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output     = model(input_tensor)
        prediction = torch.argmax(output, dim=1).squeeze().cpu().numpy()

    # Dénormalise pour affichage
    image_display = input_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    image_display = image_display * STD + MEAN
    image_display = np.clip(image_display, 0, 1)

    # Masque GT coloré
    mask_resized = np.array(Image.fromarray(mask_np.astype(np.uint8)).resize(
        (512, 512), Image.NEAREST))
    gt_color   = decode_mask(mask_resized)
    pred_color = decode_mask(prediction)

    dice = dice_score(mask_resized, prediction)

    # Stats et morpho
    stats  = compute_class_stats(prediction, CLASS_NAMES)
    morpho = compute_morphometrics(prediction, CLASS_MAP, pixel_size_um=PIXEL_SIZE_UM)

    print(f"\n=== Image #{idx} (Dice = {dice:.4f}) ===")
    for name, info in stats.items():
        print(f"  {name} : {info['pixels']} pixels ({info['percentage']}%)")
    print_morphometrics(morpho)

    report = f"""
Dice Score : {dice:.4f}

Zones détectées
-----------------------
Fond        : {stats['Fond']['pixels']} ({stats['Fond']['percentage']}%)
Ooplasme    : {stats['Cytoplasme (Ooplasme)']['pixels']} px ({stats['Cytoplasme (Ooplasme)']['percentage']}%)
ZP          : {stats['ZP (Zona Pellucida)']['pixels']} px ({stats['ZP (Zona Pellucida)']['percentage']}%)
PVS         : {stats['PVS (Espace Périvitellin)']['pixels']} px ({stats['PVS (Espace Périvitellin)']['percentage']}%)
Corps Pol.  : {stats['Corps Polaire']['pixels']} px ({stats['Corps Polaire']['percentage']}%)

Morphométrie
-----------------------"""

    if morpho.get("ooplasme"):
        report += f"\nOoplasme Diamètre : {morpho['ooplasme']['diametre_equivalent_px']:.2f} px"
    if morpho.get("zone_pellucide"):
        report += f"\nZP Épaisseur : {morpho['zone_pellucide']['epaisseur_moyenne_px']:.2f} px"
    if morpho.get("perivitellin"):
        report += f"\nPVS Épaisseur : {morpho['perivitellin']['epaisseur_moyenne_px']:.2f} px"
    if morpho.get("corps_polaire"):
        report += f"\nCorps Polaire Diamètre : {morpho['corps_polaire']['diametre_equivalent_px']:.2f} px"
    if morpho.get("ovocyte_entier"):
        report += f"\nOvocyte Diamètre : {morpho['ovocyte_entier']['diametre_equivalent_px']:.2f} px"

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    axes[0].imshow(image_display);  axes[0].set_title("Original Image", fontsize=13); axes[0].axis("off")
    axes[1].imshow(gt_color);       axes[1].set_title("Ground Truth",   fontsize=13); axes[1].axis("off")
    axes[2].imshow(pred_color);     axes[2].set_title(f"Prediction\nDice = {dice:.4f}", fontsize=13); axes[2].axis("off")
    axes[3].text(0, 1, report, va="top", fontsize=9, family="monospace")
    axes[3].set_title("Statistiques"); axes[3].axis("off")

    plt.suptitle(f"Test Image #{idx}", fontsize=16, fontweight="bold")
    plt.tight_layout()

    save_path = OUTPUT_DIR / f"prediction_{i+1}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

# =====================================================
# Mode image spécifique ou aléatoire
# =====================================================

if args.image and args.mask:
    # Mode image spécifique
    print(f"\nImage spécifique : {args.image}")
    image_np = np.array(Image.open(args.image).convert("RGB"))
    mask_np  = np.array(Image.open(args.mask).convert("L"))
    process_and_display(image_np, mask_np, idx=0, i=0)

else:
    # Mode aléatoire
    _, _, test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    indices = random.sample(range(len(test_loader.dataset)), args.n)

    for i, idx in enumerate(indices):
        image_tensor, mask_tensor = test_loader.dataset[idx]
        image_np = (image_tensor.permute(1, 2, 0).numpy() * STD + MEAN)
        image_np = np.clip(image_np * 255, 0, 255).astype(np.uint8)
        mask_np  = mask_tensor.numpy().astype(np.uint8)
        process_and_display(image_np, mask_np, idx=idx, i=i)

print("\n========================================")
print("Prediction finished successfully.")
print(f"Images saved in : {OUTPUT_DIR.resolve()}")
print("========================================")
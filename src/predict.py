"""
predict.py
=================================

Visualisation des prédictions du modèle UNet++.

Affiche :
- Image originale
- Ground Truth
- Prediction
- Mesures morphométriques (diamètres, épaisseurs, aires)

Enregistre également les figures dans le dossier predictions/.
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.unetplusplus import UNetPlusPlus
from utils.dataloader import create_dataloaders
from morphometrics import compute_morphometrics, print_morphometrics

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

# Taille d'un pixel en micromètres. Mets None si tu ne connais pas l'échelle
# (les mesures resteront alors en pixels uniquement).
PIXEL_SIZE_UM = None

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

# Noms des classes pour l'affichage des statistiques (pixels / %),
# comme dans le script DeepLabV3+.
CLASS_NAMES = {
    0: "Fond",
    1: "Cytoplasme (Ooplasme)",
    2: "ZP (Zona Pellucida)",
    3: "PVS (Espace Périvitellin)",
    4: "Corps Polaire",
}

# ⚠️ Correspondance classe -> rôle biologique POUR CE MODÈLE.
# Attention : l'ordre des classes ici est différent de celui du DeepLabV3+
# (ici Zona Pellucida = classe 2 et Périvitellin = classe 3, c'est inversé
# par rapport au DeepLabV3+). Toujours faire correspondre CLASS_MAP à
# l'ordre réel des classes du modèle utilisé.
CLASS_MAP = {
    "ooplasme":       1,  # Cytoplasme
    "zone_pellucide": 2,  # Zona Pellucida
    "perivitellin":   3,  # Périvitellin
    "corps_polaire":  4,  # Polar Body
}


def compute_class_stats(mask_pred, class_names):
    """
    Statistiques par classe (pixels + pourcentage), identiques à ce que fait
    le script DeepLabV3+.
    """
    stats = {}
    total = mask_pred.size
    for val, name in class_names.items():
        pixels = int(np.sum(mask_pred == val))
        stats[name] = {
            "pixels": pixels,
            "percentage": round(pixels / total * 100, 2),
        }
    return stats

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
        # Mesures morphométriques
        # ------------------------------------

        print(f"\n=== Image #{idx} (Dice = {dice:.4f}) ===")

        # Statistiques par classe (pixels + %), comme dans DeepLabV3+
        stats = compute_class_stats(prediction, CLASS_NAMES)
        print("\nZones détectées :")
        for name, info in stats.items():
            print(f"  {name} : {info['pixels']} pixels ({info['percentage']}%)")

        # Mesures morphométriques (diamètres, épaisseurs, aires)
        morpho = compute_morphometrics(prediction, CLASS_MAP, pixel_size_um=PIXEL_SIZE_UM)
        print_morphometrics(morpho)
        report = f"""
        Dice Score : {dice:.4f}

        Zones détectées
        -----------------------
        Fond : {stats['Fond']['pixels']} ({stats['Fond']['percentage']}%)

        Ooplasme :
        {stats['Cytoplasme (Ooplasme)']['pixels']} px
        ({stats['Cytoplasme (Ooplasme)']['percentage']}%)

        Zona Pellucida :
        {stats['ZP (Zona Pellucida)']['pixels']} px
        ({stats['ZP (Zona Pellucida)']['percentage']}%)

        PVS :
        {stats['PVS (Espace Périvitellin)']['pixels']} px
        ({stats['PVS (Espace Périvitellin)']['percentage']}%)

        Corps Polaire :
        {stats['Corps Polaire']['pixels']} px
        ({stats['Corps Polaire']['percentage']}%)

        -----------------------
        Morphométrie
        -----------------------
        """

        if morpho["ooplasme"] is not None:
           report += (
             f"\nOoplasme\n"
             f"Diamètre : "
             f"{morpho['ooplasme']['diametre_equivalent_px']:.2f} px\n"
        )

        if morpho["zone_pellucide"] is not None:
           report += (
             f"\nZP\n"
             f"Épaisseur : "
             f"{morpho['zone_pellucide']['epaisseur_moyenne_px']:.2f} px\n"
        )

        if morpho["perivitellin"] is not None:
           report += (
              f"\nPVS\n"
              f"Épaisseur : "
              f"{morpho['perivitellin']['epaisseur_moyenne_px']:.2f} px\n"
        )

        if morpho["corps_polaire"] is not None:
           report += (
              f"\nCorps Polaire\n"
              f"Diamètre : "
              f"{morpho['corps_polaire']['diametre_equivalent_px']:.2f} px\n"
        )

        if morpho["ovocyte_entier"] is not None:
          report += (
            f"\nOvocyte\n"
            f"Diamètre : "
            f"{morpho['ovocyte_entier']['diametre_equivalent_px']:.2f} px\n"
        )
        # ------------------------------------
        # Affichage
        # ------------------------------------

        fig, axes = plt.subplots(
            1,
            4,
           figsize=(24, 6),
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
        axes[3].text(
          0,
          1,
          report,
          va="top",
          fontsize=9,
          family="monospace",
        )

        axes[3].set_title("Statistiques")
        axes[3].axis("off")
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
        report_path = OUTPUT_DIR / f"prediction_{i+1}.txt"

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Image #{idx}\n")
            f.write(f"Dice Score : {dice:.4f}\n\n")

            f.write("Zones détectées\n")
            f.write("=" * 40 + "\n")

            for name, info in stats.items():
                f.write(
                  f"{name}: "
                  f"{info['pixels']} pixels "
                  f"({info['percentage']}%)\n"
               )
 
            f.write("\nMorphométrie\n")
            f.write("=" * 40 + "\n")

            for region, values in morpho.items():

                f.write(f"\n{region}\n")

                if values is None:
                   f.write("Non détecté\n")
                   continue

                for key, value in values.items():
                   f.write(f"{key}: {value}\n")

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
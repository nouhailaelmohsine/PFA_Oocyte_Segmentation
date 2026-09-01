"""
evaluate_unet_v2.py
=============================================================
Évalue UNet++ v2 (6 classes, avec GV) sur le jeu de test, avec le
détail Dice/IoU/Precision/Recall PAR CLASSE (pas seulement la moyenne
globale) — indispensable pour juger si GV est exploitable, vu que
c'est une classe minoritaire.

Méthodologie importante : les métriques par classe sont calculées à
partir des comptes TP/FP/FN AGRÉGÉS sur l'ensemble du test set (et non
moyennés image par image). Ce choix évite un biais d'inflation
artificielle : GV n'apparaît que dans une minorité d'images ; si on
moyennait un Dice par image, chaque image SANS GV où le modèle prédit
correctement "pas de GV" compterait comme un Dice de 1.0, gonflant
faussement le score moyen de la classe.

Outputs
-------
results_unet_v2/
    summary.txt              (métriques moyennes, comme la v1)
    summary.csv               (métriques moyennes par image)
    summary_per_class.csv     (Dice/IoU/Precision/Recall par classe, agrégé)
    predictions/
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models.unetplusplus import UNetPlusPlus
from utils.dataloader import create_dataloaders
from utils.classes import CLASS_NAMES, NUM_CLASSES_V2
from utils.comparison_utils import decode_mask, restore_image, create_output_directory

import matplotlib.pyplot as plt

# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

# Priorité à une copie locale rapide (Colab: /content/data/processed_v2)
# si elle existe, comme pour train_v2.py.
LOCAL_DATA_DIR = Path("/content/data/processed_v2")
DATA_DIR = LOCAL_DATA_DIR if LOCAL_DATA_DIR.exists() else ROOT / "data" / "processed_v2"

CHECKPOINT = ROOT / "checkpoints" / "v2_gv" / "best_unetpp.pth"

OUTPUT_DIR = ROOT / "results_unet_v2"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

create_output_directory(OUTPUT_DIR)
create_output_directory(PREDICTION_DIR)

NUM_CLASSES = NUM_CLASSES_V2  # 6 (fond + OOP + PVS + ZP + PBI + GV)

# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("UNet++ v2 Evaluation (6 classes, avec GV)")
print("=" * 60)
print(f"Device : {DEVICE}")
print(f"DATA_DIR : {DATA_DIR}")
print(f"CHECKPOINT : {CHECKPOINT}")

# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading model...")

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
)

checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# ==========================================================
# LOAD TEST DATA
# ==========================================================

_, _, test_loader = create_dataloaders(data_dir=DATA_DIR, batch_size=1)

print(f"Test images : {len(test_loader)}")

# ==========================================================
# METRIC HELPERS (par classe, agrégées sur tout le test set)
# ==========================================================

SMOOTH = 1e-6

# Compteurs cumulés (agrégés pixel par pixel sur tout le test set),
# un par classe.
tp_per_class = {c: 0 for c in range(NUM_CLASSES)}
fp_per_class = {c: 0 for c in range(NUM_CLASSES)}
fn_per_class = {c: 0 for c in range(NUM_CLASSES)}
n_images_with_class = {c: 0 for c in range(NUM_CLASSES)}  # nb d'images où la classe est présente dans le GT

# Métriques par image (pour la moyenne globale, comme en v1)
all_metrics = []

metric_names = ["Pixel Accuracy", "Dice", "IoU", "Precision", "Recall", "F1"]

# ==========================================================
# EVALUATION LOOP
# ==========================================================

print("\nStarting evaluation...\n")

with torch.no_grad():

    for idx, (images, masks) in enumerate(tqdm(test_loader)):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        pred = predictions.squeeze(0).cpu().numpy().astype(np.uint8)
        gt = masks.squeeze(0).cpu().numpy().astype(np.uint8)

        image = restore_image(images.squeeze(0))

        # ------------------------------------------------------------
        # Accumulation TP/FP/FN par classe (pour le détail par classe)
        # ------------------------------------------------------------
        for cls in range(NUM_CLASSES):
            gt_cls = (gt == cls)
            pred_cls = (pred == cls)

            tp = np.logical_and(gt_cls, pred_cls).sum()
            fp = np.logical_and(pred_cls, ~gt_cls).sum()
            fn = np.logical_and(~pred_cls, gt_cls).sum()

            tp_per_class[cls] += int(tp)
            fp_per_class[cls] += int(fp)
            fn_per_class[cls] += int(fn)

            if gt_cls.any():
                n_images_with_class[cls] += 1

        # ------------------------------------------------------------
        # Métriques globales pour cette image (moyenne macro sur les
        # classes de premier plan 1..NUM_CLASSES-1, comme en v1)
        # ------------------------------------------------------------
        pixel_acc = float((pred == gt).mean())

        dices, ious, precisions, recalls = [], [], [], []
        for cls in range(1, NUM_CLASSES):
            gt_cls = (gt == cls)
            pred_cls = (pred == cls)
            tp = np.logical_and(gt_cls, pred_cls).sum()
            fp = np.logical_and(pred_cls, ~gt_cls).sum()
            fn = np.logical_and(~pred_cls, gt_cls).sum()
            union = gt_cls.sum() + pred_cls.sum()

            dices.append((2 * tp + SMOOTH) / (union + SMOOTH))
            ious.append((tp + SMOOTH) / (tp + fp + fn + SMOOTH))
            precisions.append((tp + SMOOTH) / (tp + fp + SMOOTH))
            recalls.append((tp + SMOOTH) / (tp + fn + SMOOTH))

        dice = float(np.mean(dices))
        iou = float(np.mean(ious))
        precision = float(np.mean(precisions))
        recall = float(np.mean(recalls))
        f1 = (2 * precision * recall + SMOOTH) / (precision + recall + SMOOTH)

        metrics = {
            "Pixel Accuracy": pixel_acc,
            "Dice": dice,
            "IoU": iou,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }
        all_metrics.append(metrics)

        # ------------------------------------------------------------
        # Sauvegarde de la figure de prédiction
        # ------------------------------------------------------------
        gt_rgb = decode_mask(gt)
        pred_rgb = decode_mask(pred)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(gt_rgb)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(pred_rgb)
        axes[2].set_title(f"Prediction\nDice : {dice:.4f}\nIoU : {iou:.4f}")
        axes[2].axis("off")

        plt.tight_layout()
        save_path = PREDICTION_DIR / f"prediction_{idx+1:03d}.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

# ==========================================================
# MOYENNES GLOBALES (comme la v1, pour comparaison directe)
# ==========================================================

print("\nComputing average metrics...")

mean_metrics = {m: float(np.mean([r[m] for r in all_metrics])) for m in metric_names}

print("\n" + "=" * 60)
print("Global results (macro-average, classes OOP/PVS/ZP/PBI/GV)")
print("=" * 60)
for m in metric_names:
    print(f"{m:<18}: {mean_metrics[m]:.4f}")

summary_txt = OUTPUT_DIR / "summary.txt"
with open(summary_txt, "w") as f:
    f.write("=" * 60 + "\n")
    f.write("UNet++ v2 Evaluation Results (6 classes, avec GV)\n")
    f.write("=" * 60 + "\n\n")
    for m in metric_names:
        f.write(f"{m:<18}: {mean_metrics[m]:.6f}\n")
print(f"\nTXT saved : {summary_txt}")

df = pd.DataFrame(all_metrics)
df["Image"] = [f"prediction_{i+1:03d}.png" for i in range(len(df))]
df.to_csv(OUTPUT_DIR / "summary.csv", index=False)

mean_df = pd.DataFrame({"Metric": metric_names, "Value": [mean_metrics[m] for m in metric_names]})
mean_df.to_csv(OUTPUT_DIR / "summary_mean.csv", index=False)

# ==========================================================
# DÉTAIL PAR CLASSE (agrégé sur tout le test set) — LE PLUS IMPORTANT
# ==========================================================

print("\n" + "=" * 60)
print("Per-class results (aggregated over the whole test set)")
print("=" * 60)

per_class_rows = []
n_test_images = len(test_loader)

for cls in range(NUM_CLASSES):
    tp = tp_per_class[cls]
    fp = fp_per_class[cls]
    fn = fn_per_class[cls]

    dice = (2 * tp + SMOOTH) / (2 * tp + fp + fn + SMOOTH)
    iou = (tp + SMOOTH) / (tp + fp + fn + SMOOTH)
    precision = (tp + SMOOTH) / (tp + fp + SMOOTH)
    recall = (tp + SMOOTH) / (tp + fn + SMOOTH)

    row = {
        "Class": CLASS_NAMES[cls],
        "Dice": round(dice, 4),
        "IoU": round(iou, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Images_with_class_in_GT": n_images_with_class[cls],
        "Pct_of_test_set": round(100 * n_images_with_class[cls] / n_test_images, 1),
    }
    per_class_rows.append(row)

    print(
        f"{CLASS_NAMES[cls]:<12} Dice={dice:.4f}  IoU={iou:.4f}  "
        f"Precision={precision:.4f}  Recall={recall:.4f}  "
        f"(présent dans {n_images_with_class[cls]}/{n_test_images} images, "
        f"{100 * n_images_with_class[cls] / n_test_images:.1f}%)"
    )

per_class_df = pd.DataFrame(per_class_rows)
per_class_csv = OUTPUT_DIR / "summary_per_class.csv"
per_class_df.to_csv(per_class_csv, index=False)
print(f"\nCSV saved : {per_class_csv}")

print("\n" + "=" * 60)
print("Evaluation completed successfully.")
print(f"Results saved in : {OUTPUT_DIR}")
print("=" * 60)

from ultralytics import YOLO
from pathlib import Path
import torch

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = PROJECT_ROOT / "data" / "yolo" / "data.yaml"

MODEL_PATH = PROJECT_ROOT / "runs" / "yolov8n_seg" / "weights" / "best.pt"

RESULTS_DIR = PROJECT_ROOT / "runs" / "yolov8n_seg"

# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

print("=" * 60)
print("Chargement du modèle...")
print("=" * 60)

model = YOLO(str(MODEL_PATH))

# ============================================================
# TEST SUR LE JEU DE TEST
# ============================================================

print("\nEvaluation sur le jeu de test...\n")

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=512,
    batch=8,
    device=0 if torch.cuda.is_available() else "cpu",
    plots=True,
    save_json=False,
    verbose=True
)

# ============================================================
# RECUPERATION DES METRIQUES
# ============================================================

box_precision = metrics.box.mp
box_recall = metrics.box.mr
box_map50 = metrics.box.map50
box_map5095 = metrics.box.map

mask_precision = metrics.seg.mp
mask_recall = metrics.seg.mr
mask_map50 = metrics.seg.map50
mask_map5095 = metrics.seg.map

# ============================================================
# AFFICHAGE
# ============================================================

print("\n================ TEST RESULTS ================\n")

print(f"Box Precision   : {box_precision:.4f}")
print(f"Box Recall      : {box_recall:.4f}")
print(f"Box mAP50       : {box_map50:.4f}")
print(f"Box mAP50-95    : {box_map5095:.4f}")

print()

print(f"Mask Precision  : {mask_precision:.4f}")
print(f"Mask Recall     : {mask_recall:.4f}")
print(f"Mask mAP50      : {mask_map50:.4f}")
print(f"Mask mAP50-95   : {mask_map5095:.4f}")

print("\n==============================================")

# ============================================================
# SAUVEGARDE
# ============================================================

output_file = RESULTS_DIR / "test_results.txt"

with open(output_file, "w") as f:

    f.write("=========== YOLOv8 TEST RESULTS ===========\n\n")

    f.write(f"Box Precision : {box_precision:.4f}\n")
    f.write(f"Box Recall    : {box_recall:.4f}\n")
    f.write(f"Box mAP50     : {box_map50:.4f}\n")
    f.write(f"Box mAP50-95  : {box_map5095:.4f}\n\n")

    f.write(f"Mask Precision : {mask_precision:.4f}\n")
    f.write(f"Mask Recall    : {mask_recall:.4f}\n")
    f.write(f"Mask mAP50     : {mask_map50:.4f}\n")
    f.write(f"Mask mAP50-95  : {mask_map5095:.4f}\n")

print(f"\nRésultats sauvegardés dans : {output_file}")
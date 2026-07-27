from ultralytics import YOLO
from pathlib import Path
import torch

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "runs" / "yolov8n_seg" / "weights" / "best.pt"

TEST_IMAGES = PROJECT_ROOT / "data" / "yolo" / "images" / "test"

OUTPUT_DIR = PROJECT_ROOT / "runs" / "yolov8n_seg" / "predictions"

# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

print("=" * 60)
print("Chargement du modèle...")
print("=" * 60)

model = YOLO(str(MODEL_PATH))

# ============================================================
# PREDICTIONS
# ============================================================

print("\nGénération des prédictions...\n")

results = model.predict(

    source=str(TEST_IMAGES),

    imgsz=512,

    device=0 if torch.cuda.is_available() else "cpu",

    conf=0.25,

    save=True,

    save_txt=False,

    save_conf=True,

    retina_masks=True,

    project=str(OUTPUT_DIR),

    name="",

    exist_ok=True
)

print("\n========================================")
print(f"Nombre d'images traitées : {len(results)}")
print(f"Résultats enregistrés dans : {OUTPUT_DIR}")
print("========================================")
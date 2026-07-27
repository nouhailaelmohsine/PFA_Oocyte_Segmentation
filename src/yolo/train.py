from ultralytics import YOLO
from pathlib import Path
import torch
import random
import numpy as np

# ============================================================
# REPRODUCTIBILITÉ
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = PROJECT_ROOT / "data" / "yolo" / "data.yaml"

RUNS_DIR = PROJECT_ROOT / "runs"

RUN_NAME = "yolov8n_seg"

LAST_CHECKPOINT = RUNS_DIR / RUN_NAME / "weights" / "last.pt"

# ============================================================
# REPRISE OU NOUVEL ENTRAINEMENT
# ============================================================

if LAST_CHECKPOINT.exists():
    print("=" * 60)
    print("Checkpoint détecté.")
    print("Reprise automatique de l'entraînement...")
    print("=" * 60)

    model = YOLO(str(LAST_CHECKPOINT))

    model.train(
        resume=True
    )

else:

    print("=" * 60)
    print("Aucun checkpoint trouvé.")
    print("Nouvel entraînement...")
    print("=" * 60)

    model = YOLO("yolov8n-seg.pt")

    model.train(
        data=str(DATA_YAML),

        epochs=50,

        imgsz=512,

        batch=8,

        workers=4,

        device=0 if torch.cuda.is_available() else "cpu",

        optimizer="AdamW",

        lr0=1e-4,

        weight_decay=5e-4,

        patience=10,

        project=str(RUNS_DIR),

        name=RUN_NAME,

        exist_ok=True,

        pretrained=True,

        verbose=True,

        seed=SEED,

        deterministic=True,

        save=True,

        # Sauvegarde à chaque époque
        save_period=1,

        val=True,

        plots=True,
        
    )

print("\n===================================")
print("Entraînement terminé.")
print(f"Résultats : {RUNS_DIR / RUN_NAME}")
print("===================================")
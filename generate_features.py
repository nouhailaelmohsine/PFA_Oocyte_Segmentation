# generate_features.py
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import torch
sys.path.insert(0, '.')

from backend.models.unetplusplus import UNetPlusPlus
from backend.utils.morphometry import compute_morphometry

import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────
CHECKPOINT    = "outputs/checkpoints/best_unetpp.pth"
TEST_DIR      = Path("data/processed/test/images")
OUTPUT_CSV    = "outputs/features_to_label.csv"
N_IMAGES      = 100
PIXEL_SIZE_UM = 0.75

# ── Charger le modèle ─────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device : {device}")

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=5,
)
checkpoint = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
print("✅ Modèle chargé")

# ── Transform ─────────────────────────────────────────────────────────
transform = A.Compose([
    A.Resize(512, 512),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# ── Prédiction + morphométrie ─────────────────────────────────────────
image_paths = sorted(TEST_DIR.glob("*.png"))[:N_IMAGES]
rows = []

for i, img_path in enumerate(image_paths):
    try:
        # Charger et prédire
        image_np = np.array(Image.open(img_path).convert("RGB"))
        tensor = transform(image=image_np)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor)
            mask_pred = output.argmax(dim=1).squeeze().cpu().numpy()

        # Morphométrie
        morpho = compute_morphometry(mask_pred, pixel_size_um=PIXEL_SIZE_UM)

        row = {
            "image"              : img_path.name,
            "diameter_oocyte_px" : round(morpho.get("diameter_oocyte_px", 0), 2),
            "diameter_oocyte_um" : round(morpho.get("diameter_oocyte_um", 0), 2),
            "diameter_ooplasm_px": round(morpho.get("diameter_ooplasme_px", 0), 2),
            "diameter_ooplasm_um": round(morpho.get("diameter_ooplasme_um", 0), 2),
            "zp_thickness_px"    : round(morpho.get("zp_thickness_px", 0), 2),
            "zp_thickness_um"    : round(morpho.get("zp_thickness_um", 0), 2),
            "pvs_thickness_px"   : round(morpho.get("pvs_thickness_px", 0), 2),
            "pvs_thickness_um"   : round(morpho.get("pvs_thickness_um", 0), 2),
            "pbi_diameter_px"    : round(morpho.get("diameter_pbi_px", 0), 2),
            "pbi_diameter_um"    : round(morpho.get("diameter_pbi_um", 0), 2),
            "pbi_present"        : 1 if morpho["areas_px"].get("PBI", 0) > 0 else 0,
            "label"              : "",  # ← à remplir manuellement
        }

        rows.append(row)
        print(f"[{i+1}/{N_IMAGES}] ✅ {img_path.name}")

    except Exception as e:
        print(f"[{i+1}/{N_IMAGES}] ❌ {img_path.name} — {e}")

# ── Sauvegarder ───────────────────────────────────────────────────────
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ CSV généré : {OUTPUT_CSV}")
print(f"   {len(df)} images — remplis la colonne 'label' dans Excel")
print(f"   Labels possibles : MII / MI / GV / DEG")
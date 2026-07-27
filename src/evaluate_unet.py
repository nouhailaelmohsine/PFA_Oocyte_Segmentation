"""
evaluate_unet.py
=============================================================
Evaluate UNet++ on the test dataset.

Outputs
-------
results_unet/
    summary.txt
    summary.csv
    predictions/

Author : ...
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models.unetplusplus import UNetPlusPlus

from utils.dataloader import create_dataloaders
from utils.metrics import SegmentationMetrics

from utils.comparison_utils import (
    decode_mask,
    restore_image,
    create_output_directory,
)

import matplotlib.pyplot as plt

# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"

CHECKPOINT = ROOT / "checkpoints" / "best_unetpp.pth"

OUTPUT_DIR = ROOT / "results_unet"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

create_output_directory(OUTPUT_DIR)
create_output_directory(PREDICTION_DIR)

# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("UNet++ Evaluation")
print("=" * 60)
print(f"Device : {DEVICE}")

# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading model...")

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=5,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# ==========================================================
# LOAD TEST DATA
# ==========================================================

_, _, test_loader = create_dataloaders(
    data_dir=DATA_DIR,
    batch_size=1,
)

print(f"Test images : {len(test_loader)}")
metrics_calculator = SegmentationMetrics(num_classes=5)

# ==========================================================
# RESULTS
# ==========================================================

all_metrics = []

print("\nStarting evaluation...\n")
# ==========================================================
# EVALUATION LOOP
# ==========================================================

with torch.no_grad():

    for idx, (images, masks) in enumerate(tqdm(test_loader)):

        # --------------------------------------------------
        # Move to device
        # --------------------------------------------------

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # --------------------------------------------------
        # Forward
        # --------------------------------------------------

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        # --------------------------------------------------
        # Convert to numpy
        # --------------------------------------------------

        pred = (
            predictions
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        gt = (
            masks
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        image = restore_image(
            images.squeeze(0)
        )

        # --------------------------------------------------
        # Compute metrics
        # --------------------------------------------------

        metrics = metrics_calculator.compute(
            gt,
            pred,
        )

        all_metrics.append(metrics)

        # --------------------------------------------------
        # Convert masks to RGB
        # --------------------------------------------------

        gt_rgb = decode_mask(gt)

        pred_rgb = decode_mask(pred)

        # --------------------------------------------------
        # Save prediction figure
        # --------------------------------------------------

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5)
        )

        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(gt_rgb)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(pred_rgb)
        axes[2].set_title(
            (
                "Prediction\n"
                f"Dice : {metrics['Dice']:.4f}\n"
                f"IoU : {metrics['IoU']:.4f}"
            )
        )
        axes[2].axis("off")

        plt.tight_layout()

        save_path = (
            PREDICTION_DIR /
            f"prediction_{idx+1:03d}.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"[{idx+1}/{len(test_loader)}] "
            f"Saved : {save_path.name}"
        )
    # ==========================================================
# COMPUTE AVERAGE METRICS
# ==========================================================

print("\nComputing average metrics...")

metric_names = [
    "Pixel Accuracy",
    "Dice",
    "IoU",
    "Precision",
    "Recall",
    "F1",
]

mean_metrics = {}

for metric in metric_names:

    mean_metrics[metric] = np.mean(
        [result[metric] for result in all_metrics]
    )

# ==========================================================
# DISPLAY RESULTS
# ==========================================================

print("\n" + "=" * 60)
print("Evaluation completed successfully.")
print(f"Results saved in : {OUTPUT_DIR}")
print("=" * 60)

for metric in metric_names:

    print(
       f"{metric:<18}: {mean_metrics[metric]:.4f}"
    )

# ==========================================================
# SAVE TXT
# ==========================================================

summary_txt = OUTPUT_DIR / "summary.txt"

with open(summary_txt, "w") as f:

    f.write("=" * 60 + "\n")
    f.write("UNet++ Evaluation Results\n")
    f.write("=" * 60 + "\n\n")

    for metric in metric_names:

        f.write(
            f"{metric:<18}: {mean_metrics[metric]:.6f}\n"
        )

print(f"\nTXT saved : {summary_txt}")

# ==========================================================
# SAVE CSV
# ==========================================================
print("=" * 60)
print("DEBUG")
print("Number of metrics:", len(all_metrics))
print(pd.DataFrame(all_metrics).head())
print("=" * 60)
df = pd.DataFrame(all_metrics)

# Ajouter le nom de chaque image (optionnel mais recommandé)
df["Image"] = [
    f"prediction_{i+1:03d}.png"
    for i in range(len(df))
]

summary_csv = OUTPUT_DIR / "summary.csv"

df.to_csv(
    summary_csv,
    index=False,
)

print(f"CSV saved : {summary_csv}")
# ==========================================================
# SAVE AVERAGE METRICS
# ==========================================================

mean_df = pd.DataFrame({
    "Metric": metric_names,
    "Value": [mean_metrics[m] for m in metric_names],
})

mean_df.to_csv(
    OUTPUT_DIR / "summary_mean.csv",
    index=False,
)
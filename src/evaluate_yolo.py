"""
evaluate_yolo.py
=============================================================

Evaluate YOLOv8-Seg on the test dataset.

Outputs
-------
results_yolo/
    summary.txt
    summary.csv
    predictions/

Author : ...
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from ultralytics import YOLO

from utils.metrics import SegmentationMetrics

from utils.comparison_utils import (
    decode_mask,
    create_output_directory,
)

# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT
    / "runs"
    / "yolov8n_seg"
    / "weights"
    / "best.pt"
)

TEST_IMAGES = (
    ROOT
    / "data"
    / "processed"
    / "test"
    / "images"
)

TEST_MASKS = (
    ROOT
    / "data"
    / "processed"
    / "test"
    / "masks"
)

OUTPUT_DIR = ROOT / "results_yolo"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

create_output_directory(OUTPUT_DIR)
create_output_directory(PREDICTION_DIR)

# ==========================================================
# LOAD MODEL
# ==========================================================

print("=" * 60)
print("YOLOv8-Seg Evaluation")
print("=" * 60)

print("\nLoading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")

# ==========================================================
# METRICS
# ==========================================================

metrics_calculator = SegmentationMetrics(num_classes=5)

all_metrics = []

image_paths = sorted(TEST_IMAGES.glob("*.png"))

print(f"\nNumber of test images: {len(image_paths)}")

print("\nStarting evaluation...\n")
# ==========================================================
# EVALUATION LOOP
# ==========================================================

for image_path in tqdm(image_paths):

    image_name = image_path.stem

    # ------------------------------------------------------
    # Load image
    # ------------------------------------------------------

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Image not found: {image_path}")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    # ------------------------------------------------------
    # Load Ground Truth
    # ------------------------------------------------------

    gt_path = TEST_MASKS / image_path.name

    if not gt_path.exists():
        gt_path = TEST_MASKS / f"{image_path.stem}_mask.png"
    print("=" * 50)
    print("Image :", image_path.name)
    print("Essai 1 :", TEST_MASKS / image_path.name)
    print("Existe :", (TEST_MASKS / image_path.name).exists())
    print("Chemin utilisé :", gt_path)
    gt = cv2.imread(
        str(gt_path),
        cv2.IMREAD_GRAYSCALE
     )

    if gt is None:
        print(f"Ground Truth not found: {gt_path}")
        continue

    # ------------------------------------------------------
    # YOLO inference
    # ------------------------------------------------------

    results = model.predict(
        source=image,
        verbose=False,
        retina_masks=True
    )

    result = results[0]

    # ------------------------------------------------------
    # Build prediction mask
    # ------------------------------------------------------

    pred = np.zeros((height, width), dtype=np.uint8)

    if result.masks is not None:

        masks = result.masks.data.cpu().numpy()

        classes = (
            result.boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )

        for cls, mask in zip(classes, masks):

            if mask.shape != (height, width):

                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            else:
                mask = mask > 0.5

            pred[mask] = cls + 1

    # ------------------------------------------------------
    # Compute metrics
    # ------------------------------------------------------

    metrics = metrics_calculator.compute(gt, pred)

    metrics["Image"] = image_name

    all_metrics.append(metrics)

    # ------------------------------------------------------
    # Visualization
    # ------------------------------------------------------

    gt_rgb = decode_mask(gt)

    pred_rgb = decode_mask(pred)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gt_rgb)
    axes[1].set_title("Ground Truth", fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(pred_rgb)
    axes[2].set_title(
        (
            "YOLOv8-Seg\n"
            f"Dice : {metrics['Dice']:.4f}\n"
            f"IoU : {metrics['IoU']:.4f}\n"
            f"F1 : {metrics['F1']:.4f}"
        ),
        fontsize=11,
    )
    axes[2].axis("off")

    plt.tight_layout()

    plt.savefig(
        PREDICTION_DIR / f"{image_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
    # ==========================================================
# SAVE RESULTS
# ==========================================================

print("\nEvaluation completed.\n")

# ----------------------------------------------------------
# Check results
# ----------------------------------------------------------

if len(all_metrics) == 0:
    raise RuntimeError(
        "No prediction was evaluated. Check image and mask paths."
    )

# ----------------------------------------------------------
# Convert metrics to DataFrame
# ----------------------------------------------------------

results_df = pd.DataFrame(all_metrics)

results_df.to_csv(
    OUTPUT_DIR / "summary.csv",
    index=False
)

# ----------------------------------------------------------
# Compute average metrics
# ----------------------------------------------------------

mean_metrics = (
    results_df
    .drop(columns=["Image"])
    .mean()
)

# ----------------------------------------------------------
# Save summary.txt
# ----------------------------------------------------------

with open(OUTPUT_DIR / "summary.txt", "w") as f:

    f.write("=" * 60 + "\n")
    f.write("YOLOv8-Seg Evaluation Summary\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Test images: {len(image_paths)}\n\n")

    f.write("Average Metrics\n")
    f.write("-" * 60 + "\n")

    for metric, value in mean_metrics.items():
        f.write(f"{metric:<18}: {value:.4f}\n")

    f.write("-" * 60 + "\n\n")
    f.write("Per-image metrics are available in summary.csv\n")

# ----------------------------------------------------------
# Print results
# ----------------------------------------------------------

print("=" * 60)
print("Average Results")
print("=" * 60)

for metric, value in mean_metrics.items():
    print(f"{metric:<18}: {value:.4f}")

print("=" * 60)

print(f"\nResults saved to: {OUTPUT_DIR}")
print(f"Prediction figures saved to: {PREDICTION_DIR}")

print("\nEvaluation finished successfully!")
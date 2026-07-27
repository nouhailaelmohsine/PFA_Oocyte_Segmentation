"""
compare_predictions.py
=============================================================
Compare UNet++ and YOLOv8-Seg predictions on the test dataset.

Outputs
-------
comparison_results/
    comparison_001.png
    comparison_002.png
    ...
    summary.csv
    summary.txt
    comparison_table.csv
    comparison_table.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

from models.unetplusplus import UNetPlusPlus

from utils.dataloader import create_dataloaders
from utils.metrics import SegmentationMetrics

from utils.comparison_utils import (
    restore_image,
    yolo_to_multiclass_mask,
    plot_comparison,
    save_metrics_table,
    create_output_directory,
)

# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"

CHECKPOINT = (
    ROOT
    / "checkpoints"
    / "best_unetpp.pth"
)

YOLO_MODEL = (
    ROOT
    / "runs"
    / "yolov8n_seg"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = (
    ROOT
    / "comparison_results"
)

create_output_directory(OUTPUT_DIR)
# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("Prediction Comparison")
print("=" * 60)
print(f"\nDevice : {DEVICE}")

# ==========================================================
# LOAD UNET++
# ==========================================================

print("\nLoading UNet++...")

unet = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=5,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
)

unet.load_state_dict(
    checkpoint["model_state_dict"]
)

unet.to(DEVICE)
unet.eval()

print("UNet++ loaded successfully.")

# ==========================================================
# LOAD YOLO
# ==========================================================

print("\nLoading YOLOv8-Seg...")

yolo = YOLO(str(YOLO_MODEL))

print("YOLOv8-Seg loaded successfully.")

# ==========================================================
# DATALOADER
# ==========================================================

print("\nLoading test dataset...")

_, _, test_loader = create_dataloaders(
    data_dir=DATA_DIR,
    batch_size=1,
    num_workers=2,
)

print(f"Number of test images : {len(test_loader)}")

# ==========================================================
# METRICS
# ==========================================================

metrics = SegmentationMetrics(num_classes=5)

unet_scores = []

yolo_scores = []

print("\nStarting comparison...\n")
# ==========================================================
# INFERENCE
# ==========================================================

with torch.no_grad():

    for idx, (images, masks) in enumerate(tqdm(test_loader)):

        # --------------------------------------------------
        # DATA
        # --------------------------------------------------

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # --------------------------------------------------
        # UNET++ PREDICTION
        # --------------------------------------------------

        outputs = unet(images)

        unet_pred = torch.argmax(outputs, dim=1)

        unet_pred = (
            unet_pred.squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        # --------------------------------------------------
        # GROUND TRUTH
        # --------------------------------------------------

        gt = (
            masks.squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        # --------------------------------------------------
        # ORIGINAL IMAGE
        # --------------------------------------------------

        image = restore_image(images.squeeze(0))

        image_uint8 = (
            image * 255
        ).astype(np.uint8)

        height, width = gt.shape

        # --------------------------------------------------
        # YOLOv8-Seg PREDICTION
        # --------------------------------------------------

        yolo_result = yolo.predict(
            source=image_uint8,
            imgsz=512,
            conf=0.25,
            verbose=False,
            save=False,
        )[0]

        yolo_pred = yolo_to_multiclass_mask(
            yolo_result,
            (height, width),
        )

        # --------------------------------------------------
        # COMPUTE METRICS
        # --------------------------------------------------

        unet_metrics = metrics.compute(
            gt,
            unet_pred,
        )

        yolo_metrics = metrics.compute(
            gt,
            yolo_pred,
        )

        unet_scores.append(unet_metrics)

        yolo_scores.append(yolo_metrics)

        # --------------------------------------------------
        # SAVE COMPARISON FIGURE
        # --------------------------------------------------

        figure_name = (
            f"comparison_{idx + 1:03d}.png"
        )

        plot_comparison(
            image=image,
            gt=gt,
            unet_pred=unet_pred,
            yolo_pred=yolo_pred,
            unet_metrics=unet_metrics,
            yolo_metrics=yolo_metrics,
            image_name=figure_name,
            save_path=OUTPUT_DIR / figure_name,
        )

        print(
            f"[{idx + 1}/{len(test_loader)}] "
            f"{figure_name} saved."
        )

# ==========================================================
# BUILD DATAFRAMES
# ==========================================================

print("\nComputing average metrics...")

unet_df = pd.DataFrame(unet_scores)

yolo_df = pd.DataFrame(yolo_scores)

unet_df.to_csv(
    OUTPUT_DIR / "summary_unet.csv",
    index=False,
)

yolo_df.to_csv(
    OUTPUT_DIR / "summary_yolo.csv",
    index=False,
)

# ==========================================================
# COMPUTE AVERAGE METRICS
# ==========================================================

metrics_names = [
    "Pixel Accuracy",
    "Dice",
    "IoU",
    "Precision",
    "Recall",
    "F1",
]

unet_mean = unet_df[metrics_names].mean()

yolo_mean = yolo_df[metrics_names].mean()

# ==========================================================
# COMPARISON TABLE
# ==========================================================

comparison_df = pd.DataFrame({
    "Metric": metrics_names,
    "UNet++": [unet_mean[m] for m in metrics_names],
    "YOLOv8-Seg": [yolo_mean[m] for m in metrics_names],
})

comparison_df["Best Model"] = comparison_df.apply(
    lambda row:
    "UNet++"
    if row["UNet++"] >= row["YOLOv8-Seg"]
    else "YOLOv8-Seg",
    axis=1,
)

comparison_df.to_csv(
    OUTPUT_DIR / "comparison_table.csv",
    index=False,
)

save_metrics_table(
    comparison_df,
    OUTPUT_DIR / "comparison_table.png",
)

# ==========================================================
# GLOBAL SCORE
# ==========================================================

unet_score = unet_mean.mean()

yolo_score = yolo_mean.mean()

best_model = (
    "UNet++"
    if unet_score >= yolo_score
    else "YOLOv8-Seg"
)

# ==========================================================
# SAVE SUMMARY
# ==========================================================

with open(
    OUTPUT_DIR / "summary.txt",
    "w",
) as f:

    f.write("=" * 60 + "\n")
    f.write("Prediction Comparison Summary\n")
    f.write("=" * 60 + "\n\n")

    f.write("Average Metrics\n")
    f.write("-" * 60 + "\n")

    for metric in metrics_names:

        f.write(
            f"{metric:<18}"
            f"UNet++ = {unet_mean[metric]:.4f} | "
            f"YOLOv8-Seg = {yolo_mean[metric]:.4f}\n"
        )

    f.write("\n")

    f.write(
        f"Global Score (UNet++)     : {unet_score:.4f}\n"
    )

    f.write(
        f"Global Score (YOLOv8-Seg) : {yolo_score:.4f}\n\n"
    )

    f.write(
        f"Best Overall Model : {best_model}\n"
    )

# ==========================================================
# PRINT RESULTS
# ==========================================================

print("\n" + "=" * 60)
print("Comparison Completed")
print("=" * 60)

print("\nAverage Metrics\n")

print(comparison_df)

print(f"\nBest Overall Model : {best_model}")

print(f"\nGlobal Score UNet++     : {unet_score:.4f}")

print(f"Global Score YOLOv8-Seg : {yolo_score:.4f}")

print(f"\nResults saved to : {OUTPUT_DIR}")

print("\nDone!")
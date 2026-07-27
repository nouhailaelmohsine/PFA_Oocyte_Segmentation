"""
comparison.py
=============================================================

Compare the performance of UNet++ and YOLOv8-Seg.

This script:

- loads evaluation results
- compares metrics
- generates comparison plots
- saves a comparison table
- writes a summary report

Author : ...
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from utils.comparison_utils import (
    create_output_directory,
    save_metrics_table,
)

# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

UNET_RESULTS = (
    ROOT
    / "results_unet"
    / "summary.csv"
)

YOLO_RESULTS = (
    ROOT
    / "results_yolo"
    / "summary.csv"
)

OUTPUT_DIR = (
    ROOT
    / "comparison_results"
)

create_output_directory(OUTPUT_DIR)

# ==========================================================
# LOAD RESULTS
# ==========================================================

print("=" * 60)
print("Model Comparison")
print("=" * 60)

print("\nLoading evaluation results...")
if not UNET_RESULTS.exists():
    raise FileNotFoundError(
        f"UNet results not found:\n{UNET_RESULTS}"
    )

if not YOLO_RESULTS.exists():
    raise FileNotFoundError(
        f"YOLO results not found:\n{YOLO_RESULTS}"
    )
unet_df = pd.read_csv(UNET_RESULTS)

yolo_df = pd.read_csv(YOLO_RESULTS)

print("Results loaded successfully.")
# ==========================================================
# COMPUTE AVERAGE METRICS
# ==========================================================

metrics = [
    "Pixel Accuracy",
    "Dice",
    "IoU",
    "Precision",
    "Recall",
    "F1",
]

unet_mean = unet_df[metrics].mean()

yolo_mean = yolo_df[metrics].mean()

# ==========================================================
# BUILD COMPARISON TABLE
# ==========================================================

comparison_df = pd.DataFrame({
    "Metric": metrics,
    "UNet++": [unet_mean[m] for m in metrics],
    "YOLOv8-Seg": [yolo_mean[m] for m in metrics],
})

comparison_df["Best Model"] = comparison_df.apply(
    lambda row: (
        "UNet++"
        if row["UNet++"] >= row["YOLOv8-Seg"]
        else "YOLOv8-Seg"
    ),
    axis=1,
)

# ==========================================================
# SAVE TABLE
# ==========================================================

comparison_df.to_csv(
    OUTPUT_DIR / "comparison_table.csv",
    index=False,
)

save_metrics_table(
    comparison_df,
    OUTPUT_DIR / "comparison_table.png",
)

print("\nComparison table created successfully.\n")

print(comparison_df)
# ==========================================================
# COMPARISON PLOTS
# ==========================================================

for metric in metrics:

    plt.figure(figsize=(6, 5))

    plt.bar(
        ["UNet++", "YOLOv8-Seg"],
        [
            unet_mean[metric],
            yolo_mean[metric],
        ],
    )

    plt.ylabel(metric)
    plt.title(f"Comparison of {metric}")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{metric.lower().replace(' ', '_')}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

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
    f.write("Model Comparison Summary\n")
    f.write("=" * 60 + "\n\n")

    f.write("Average Metrics\n")
    f.write("-" * 60 + "\n")

    for metric in metrics:

        f.write(
            f"{metric:<18}"
            f"UNet++ = {unet_mean[metric]:.4f} | "
            f"YOLOv8-Seg = {yolo_mean[metric]:.4f}\n"
        )

    f.write("\n")

    f.write(f"Global Score (UNet++)     : {unet_score:.4f}\n")
    f.write(f"Global Score (YOLOv8-Seg) : {yolo_score:.4f}\n\n")

    f.write(f"Best Overall Model: {best_model}\n")

# ==========================================================
# PRINT RESULTS
# ==========================================================

print("=" * 60)
print("Comparison Completed")
print("=" * 60)

print(f"\nBest Overall Model : {best_model}")

print(f"\nGlobal Score UNet++     : {unet_score:.4f}")
print(f"Global Score YOLOv8-Seg : {yolo_score:.4f}")

print(f"\nResults saved to : {OUTPUT_DIR}")

print("\nDone!")
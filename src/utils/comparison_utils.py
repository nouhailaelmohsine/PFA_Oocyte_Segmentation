"""
comparison_utils.py
============================================================

Utility functions for comparing UNet++ and YOLOv8-Seg
predictions on multiclass semantic segmentation.

Classes:
    0 : Background
    1 : OOP
    2 : PVS
    3 : ZP
    4 : PBI
"""

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "Background",
    1: "OOP",
    2: "PVS",
    3: "ZP",
    4: "PBI",
}


# ============================================================
# CLASS COLORS
# ============================================================

CLASS_COLORS = {
    0: (0, 0, 0),          # Background - Black
    1: (255, 0, 0),        # OOP - Red
    2: (0, 255, 0),        # PVS - Green
    3: (0, 0, 255),        # ZP - Blue
    4: (255, 255, 0),      # PBI - Yellow
}


# ============================================================
# DECODE MASK
# ============================================================

def decode_mask(mask):
    """
    Convert a multiclass mask into an RGB image.

    Parameters
    ----------
    mask : ndarray
        Segmentation mask.

    Returns
    -------
    ndarray
        RGB visualization.
    """

    rgb = np.zeros(
        (*mask.shape, 3),
        dtype=np.uint8
    )

    for class_id, color in CLASS_COLORS.items():

        rgb[mask == class_id] = color

    return rgb


# ============================================================
# RESTORE IMAGE
# ============================================================

def restore_image(image):

    if hasattr(image, "cpu"):
        image = image.cpu().numpy()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    image = image * std + mean
    image = np.clip(image, 0, 1)

    return (255 * image).astype(np.uint8)


# ============================================================
# YOLO TO MULTICLASS MASK
# ============================================================

def yolo_to_multiclass_mask(result, image_shape):
    """
    Convert YOLOv8-Seg prediction into a multiclass mask.

    Parameters
    ----------
    result
        Prediction returned by YOLO.

    image_shape : tuple
        (height, width)

    Returns
    -------
    ndarray
        Mask with values:

        0 Background
        1 OOP
        2 PVS
        3 ZP
        4 PBI
    """

    height, width = image_shape

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if result.masks is None:
        return mask

    masks = result.masks.data.cpu().numpy()

    classes = result.boxes.cls.cpu().numpy().astype(int)

    for cls, instance_mask in zip(classes, masks):

        if instance_mask.shape != (height, width):

           import cv2

           instance_mask = cv2.resize(
              instance_mask.astype(np.uint8),
              (width, height),
              interpolation=cv2.INTER_NEAREST,
           ).astype(bool)

        else:

          instance_mask = instance_mask > 0.5

        mask[instance_mask] = cls + 1

    return mask
# ============================================================
# COMPARISON FIGURE
# ============================================================

def plot_comparison(
    image,
    gt,
    unet_pred,
    yolo_pred,
    unet_metrics,
    yolo_metrics,
    image_name,
    save_path,
):
    """
    Create and save comparison figure.
    """

    gt_rgb = decode_mask(gt)
    unet_rgb = decode_mask(unet_pred)
    yolo_rgb = decode_mask(yolo_pred)

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 6)
    )

    # --------------------------------------------------
    # Original
    # --------------------------------------------------

    axes[0].imshow(image)
    axes[0].set_title(
        "Original Image",
        fontsize=13,
        fontweight="bold"
    )
    axes[0].axis("off")

    # --------------------------------------------------
    # Ground Truth
    # --------------------------------------------------

    axes[1].imshow(gt_rgb)
    axes[1].set_title(
        "Ground Truth",
        fontsize=13,
        fontweight="bold"
    )
    axes[1].axis("off")

    # --------------------------------------------------
    # UNet++
    # --------------------------------------------------

    axes[2].imshow(unet_rgb)

    axes[2].set_title(
        (
            "UNet++\n"
            f"Dice : {unet_metrics['Dice']:.4f}\n"
            f"IoU  : {unet_metrics['IoU']:.4f}\n"
            f"F1   : {unet_metrics['F1']:.4f}"
        ),
        fontsize=11
    )

    axes[2].axis("off")

    # --------------------------------------------------
    # YOLO
    # --------------------------------------------------

    axes[3].imshow(yolo_rgb)

    axes[3].set_title(
        (
            "YOLOv8-Seg\n"
            f"Dice : {yolo_metrics['Dice']:.4f}\n"
            f"IoU  : {yolo_metrics['IoU']:.4f}\n"
            f"F1   : {yolo_metrics['F1']:.4f}"
        ),
        fontsize=11
    )

    axes[3].axis("off")

    # --------------------------------------------------
    # Global title
    # --------------------------------------------------

    plt.suptitle(
        image_name,
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# SAVE METRICS TABLE
# ============================================================

def save_metrics_table(
    comparison_df,
    output_file,
):
    """
    Save a comparison table as a PNG image.

    Parameters
    ----------
    comparison_df : pandas.DataFrame
        DataFrame containing the comparison results.

    output_file : str or Path
        Output image path.
    """

    fig, ax = plt.subplots(
        figsize=(8, 3)
    )

    ax.axis("off")

    table = ax.table(
        cellText=comparison_df.round(4).values,
        colLabels=comparison_df.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 1.8)
    table.auto_set_column_width(
      col=list(range(len(comparison_df.columns)))
     )
    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

def create_output_directory(path):

    path = Path(path)

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def class_distribution(mask):

    values, counts = np.unique(
        mask,
        return_counts=True
    )

    stats = {}

    for value, count in zip(values, counts):

        stats[CLASS_NAMES[int(value)]] = int(count)

    return stats


# ============================================================
# IMAGE INFORMATION
# ============================================================

def print_image_information(
    image_name,
    unet_metrics,
    yolo_metrics,
):

    print()

    print("=" * 60)

    print(image_name)

    print("=" * 60)

    print()

    print("UNet++")

    for key, value in unet_metrics.items():

        print(f"{key:10s}: {value:.4f}")

    print()

    print("YOLOv8-Seg")

    for key, value in yolo_metrics.items():

        print(f"{key:10s}: {value:.4f}")

    print()
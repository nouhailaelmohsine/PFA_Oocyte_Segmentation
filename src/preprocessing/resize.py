"""
resize.py
=========
Redimensionne les images (interpolation bilinéaire) et les masques
(interpolation NEAREST pour ne pas créer de nouvelles classes).
"""

import argparse
from pathlib import Path

from PIL import Image


def resize_pair(image_path, mask_path, out_image_path, out_mask_path, size=(512, 512)):
    image = Image.open(image_path).convert("RGB").resize(size, Image.BILINEAR)
    mask = Image.open(mask_path).convert("L").resize(size, Image.NEAREST)

    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)

    image.save(out_image_path)
    mask.save(out_mask_path)


def resize_directory(images_dir, masks_dir, out_images_dir, out_masks_dir, size=(512, 512)):
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    out_images_dir, out_masks_dir = Path(out_images_dir), Path(out_masks_dir)

    image_paths = sorted(images_dir.glob("*.*"))
    traites = 0
    for img_path in image_paths:
        if img_path.suffix == "" or img_path.name == ".gitkeep":
            continue

        # Cherche avec _mask d'abord, puis sans
        mask_path = masks_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            mask_path = masks_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            print(f"[WARN] Masque manquant pour {img_path.name}, ignoré.")
            continue

        resize_pair(
            img_path,
            mask_path,
            out_images_dir / f"{img_path.stem}.png",
            out_masks_dir / f"{img_path.stem}.png",
            size=size,
        )
        traites += 1

    print(f"Redimensionnement terminé : {traites} paires traitées → {size}")


def main():
    parser = argparse.ArgumentParser(description="Redimensionner images + masques")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--out_images_dir", required=True)
    parser.add_argument("--out_masks_dir", required=True)
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512])
    args = parser.parse_args()

    resize_directory(
        args.images_dir, args.masks_dir, args.out_images_dir, args.out_masks_dir,
        size=tuple(args.size),
    )


if __name__ == "__main__":
    main()

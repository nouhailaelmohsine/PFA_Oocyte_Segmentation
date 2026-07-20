"""
split.py
========
Sépare les données prétraitées (images + masques) en train / val / test
et copie les fichiers dans data/processed/<split>/{images,masks}.

Usage :
    python -m src.preprocessing.split \
        --images_dir data/raw/zenodo/input \
        --masks_dir  data/raw/zenodo/mask \
        --out_dir    data/processed \
        --ratios 0.7 0.15 0.15 \
        --seed 42
"""

import argparse
import random
import shutil
from pathlib import Path


def split_dataset(images_dir, masks_dir, out_dir, ratios=(0.7, 0.15, 0.15), seed=42):
    assert abs(sum(ratios) - 1.0) < 1e-6, "Les ratios doivent sommer à 1.0"

    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    out_dir = Path(out_dir)

    image_paths = sorted(images_dir.glob("*.*"))
    pairs = []
    for img_path in image_paths:
        # Ignorer les fichiers système
        if img_path.name.startswith("."):
            continue

        # Cherche avec _mask d'abord, puis sans _mask
        mask_path = masks_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            mask_path = masks_dir / f"{img_path.stem}.png"

        if mask_path.exists():
            pairs.append((img_path, mask_path))
        else:
            print(f"[WARN] Masque manquant pour {img_path.name}, exclu du split.")

    random.seed(seed)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    for split_name, split_pairs in splits.items():
        img_out = out_dir / split_name / "images"
        mask_out = out_dir / split_name / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        for img_path, mask_path in split_pairs:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(mask_path, mask_out / mask_path.name)

        print(f"{split_name}: {len(split_pairs)} images")

    print(f"\nTotal : {n} paires image/masque réparties dans {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Split train/val/test")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(args.images_dir, args.masks_dir, args.out_dir, tuple(args.ratios), args.seed)


if __name__ == "__main__":
    main()
"""
check_alignment.py
===================
Vérifie que chaque image possède bien un masque correspondant, que les
tailles correspondent, et génère des visualisations de contrôle après
redimensionnement / augmentation, pour détecter tout décalage entre une
image et son masque.

Usage :
    python -m src.preprocessing.check_alignment \
        --images_dir data/processed/train/images \
        --masks_dir  data/processed/train/masks \
        --sample_out outputs/predictions/alignment_check \
        --n_samples 5
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image


def check_pair(img_path: Path, mask_path: Path):
    """Vérifie l'existence du masque et la correspondance des tailles."""
    problems = []

    if not mask_path.exists():
        problems.append("masque manquant")
        return problems

    with Image.open(img_path) as im, Image.open(mask_path) as mk:
        if im.size != mk.size:
            problems.append(f"taille différente: image={im.size} masque={mk.size}")

    return problems


def check_directory(images_dir, masks_dir):
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)

    image_paths = sorted(images_dir.glob("*.*"))
    if not image_paths:
        print(f"Aucune image trouvée dans {images_dir}")
        return []

    all_problems = {}
    for img_path in image_paths:
        mask_path = masks_dir / f"{img_path.stem}.png"
        problems = check_pair(img_path, mask_path)
        if problems:
            all_problems[img_path.name] = problems

    print(f"{len(image_paths)} images vérifiées.")
    if all_problems:
        print(f"\n[PROBLEMES DETECTES] {len(all_problems)} paire(s) incorrecte(s) :")
        for name, problems in all_problems.items():
            print(f"  - {name}: {', '.join(problems)}")
    else:
        print("Toutes les paires image/masque sont correctement alignées.")

    return all_problems


def save_overlay_samples(images_dir, masks_dir, out_dir, n_samples=5, seed=42):
    """Sauvegarde quelques superpositions image + contour du masque pour contrôle visuel."""
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob("*.*"))
    random.seed(seed)
    sample = random.sample(image_paths, min(n_samples, len(image_paths)))

    for img_path in sample:
        mask_path = masks_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            continue

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        if image.shape[:2] != mask.shape[:2]:
            print(f"[SKIP] {img_path.name}: tailles incompatibles pour l'overlay")
            continue

        overlay = image.copy()
        # colore en rouge semi-transparent les pixels appartenant à une classe (mask > 0)
        colored = np.zeros_like(image)
        colored[..., 0] = 255
        alpha = (mask > 0).astype(np.float32)[..., None] * 0.4
        overlay = (overlay * (1 - alpha) + colored * alpha).astype(np.uint8)

        Image.fromarray(overlay).save(out_dir / f"overlay_{img_path.stem}.png")

    print(f"\n{len(sample)} overlay(s) de contrôle sauvegardé(s) dans {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Vérification alignement image/masque")
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--sample_out", default=None, help="Dossier pour sauvegarder des overlays de contrôle")
    parser.add_argument("--n_samples", type=int, default=5)
    args = parser.parse_args()

    check_directory(args.images_dir, args.masks_dir)

    if args.sample_out:
        save_overlay_samples(args.images_dir, args.masks_dir, args.sample_out, args.n_samples)


if __name__ == "__main__":
    main()

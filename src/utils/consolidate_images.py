"""
consolidate_images.py
=========================================================
Regroupe dans un seul dossier toutes les images sources
correspondant aux masques déjà générés par convert_masks.py.

Nécessaire car les images sont réparties dans plusieurs dossiers
(clin1/input, clin2/input, ...), alors que check_alignment.py et
split.py attendent un seul --images_dir.

Usage :
    python src/utils/consolidate_images.py \
        --masks_dir data/raw_v2/masks \
        --out_images_dir data/raw_v2/images \
        --source_dirs "C:\\...\\clin1\\input" "C:\\...\\clin2\\input" ["C:\\...\\clin1_test\\input" ...]
"""

import argparse
import shutil
from pathlib import Path


def consolidate(masks_dir, out_images_dir, source_dirs):
    masks_dir = Path(masks_dir)
    out_images_dir = Path(out_images_dir)
    out_images_dir.mkdir(parents=True, exist_ok=True)
    source_dirs = [Path(d) for d in source_dirs]

    mask_paths = sorted(masks_dir.glob("*.png"))
    if not mask_paths:
        print(f"Aucun masque trouvé dans {masks_dir}")
        return

    n_found, n_missing = 0, 0
    missing_names = []

    for mask_path in mask_paths:
        stem = mask_path.stem
        found = False

        for source_dir in source_dirs:
            for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
                candidate = source_dir / f"{stem}{ext}"
                if candidate.exists():
                    shutil.copy2(candidate, out_images_dir / f"{stem}.png"
                                 if ext == ".png" else out_images_dir / candidate.name)
                    found = True
                    break
            if found:
                break

        if found:
            n_found += 1
        else:
            n_missing += 1
            missing_names.append(stem)

    print(f"\nRegroupement terminé : {n_found} images copiées dans {out_images_dir}")
    if n_missing:
        print(f"{n_missing} image(s) introuvable(s) (masque orphelin, sera exclu du split) :")
        for name in missing_names[:20]:
            print(f"  - {name}")
        if n_missing > 20:
            print(f"  ... et {n_missing - 20} de plus.")


def main():
    parser = argparse.ArgumentParser(description="Regroupe les images sources dans un seul dossier")
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--out_images_dir", required=True)
    parser.add_argument("--source_dirs", nargs="+", required=True,
                         help="Liste des dossiers où chercher les images (clin1/input, clin2/input, ...)")
    args = parser.parse_args()

    consolidate(args.masks_dir, args.out_images_dir, args.source_dirs)


if __name__ == "__main__":
    main()
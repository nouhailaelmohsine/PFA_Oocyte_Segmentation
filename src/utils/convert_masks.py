"""
convert_masks.py
=========================================================
Convertit les annotations LabelMe (fichiers .json contenant des
polygones OOP/PVS/ZP/PBI/GV) en masques de segmentation PNG
mono-canal, avec les valeurs de pixel définies dans utils/classes.py :

    0 = fond
    1 = OOP  (ooplasme)
    2 = PVS  (espace périvitellin)
    3 = ZP   (zona pellucida)
    4 = PBI  (corps polaire)
    5 = GV   (vésicule germinale / noyau)

Toutes les images n'ont pas forcément un polygone GV (seules celles
où le noyau était visible ont été réannotées) : c'est normal, le
masque résultant aura simplement 0 pixel de classe 5 pour ces
images-là.

Usage :
    python src/utils/convert_masks.py \
        --json_dir   "C:\\Users\\oumni\\Zenodo_Annotations\\annotations_A" \
        --images_dir "C:\\Users\\oumni\\Downloads\\SegmentationCortex.tar\\SegmentationCortex\\human\\clin2\\input" \
        --out_masks_dir data/raw_v2/masks

    (lancé directement avec son chemin, PAS avec -m — car ce script vit
    dans src/utils/ et importe son voisin classes.py par nom simple ;
    l'exécution directe ajoute automatiquement src/utils/ au chemin de
    recherche Python, ce qui rend cet import "from classes import ..."
    valide sans rien configurer de plus)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from classes import LABEL_TO_VALUE, PAINT_ORDER, normalize_label


def polygon_mask_from_json(json_path: Path, image_size):
    """Construit un masque mono-canal (mode 'L') à partir d'un fichier
    LabelMe .json et de la taille (width, height) de l'image."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)

    shapes_by_label = {}
    for shape in data.get("shapes", []):
        raw_label = shape.get("label", "")
        canonical = normalize_label(raw_label)
        if canonical is None:
            print(f"  [WARN] Label inconnu '{raw_label!r}' ignoré dans {json_path.name}")
            continue
        shapes_by_label.setdefault(canonical, []).append(shape)

    for label in PAINT_ORDER:
        for shape in shapes_by_label.get(label, []):
            points = [tuple(pt) for pt in shape["points"]]
            if len(points) < 3:
                continue
            draw.polygon(points, fill=LABEL_TO_VALUE[label])

    return mask


def convert_directory(json_dir, images_dir, out_masks_dir):
    json_dir = Path(json_dir)
    images_dir = Path(images_dir)
    out_masks_dir = Path(out_masks_dir)
    out_masks_dir.mkdir(parents=True, exist_ok=True)

    json_paths = sorted(json_dir.glob("*.json"))
    if not json_paths:
        print(f"Aucun fichier .json trouvé dans {json_dir}")
        return

    n_ok, n_gv, n_errors = 0, 0, 0

    for json_path in json_paths:
        stem = json_path.stem

        image_path = None
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            candidate = images_dir / f"{stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            print(f"[SKIP] Image introuvable pour {json_path.name}")
            n_errors += 1
            continue

        with Image.open(image_path) as im:
            size = im.size

        try:
            mask = polygon_mask_from_json(json_path, size)
        except Exception as exc:
            print(f"[ERROR] {json_path.name}: {exc}")
            n_errors += 1
            continue

        out_path = out_masks_dir / f"{stem}.png"
        mask.save(out_path)

        if (np.array(mask) == LABEL_TO_VALUE["GV"]).any():
            n_gv += 1

        n_ok += 1

    print(f"\nConversion terminée : {n_ok} masques générés dans {out_masks_dir}")
    print(f"  dont {n_gv} masques contenant la classe GV")
    if n_errors:
        print(f"  {n_errors} fichier(s) ignoré(s) (voir avertissements ci-dessus)")


def main():
    parser = argparse.ArgumentParser(description="JSON LabelMe -> masques PNG (6 classes, avec GV)")
    parser.add_argument("--json_dir", required=True, help="Dossier contenant les .json LabelMe")
    parser.add_argument("--images_dir", required=True, help="Dossier contenant les images sources")
    parser.add_argument("--out_masks_dir", required=True, help="Dossier de sortie pour les masques PNG")
    args = parser.parse_args()

    convert_directory(args.json_dir, args.images_dir, args.out_masks_dir)


if __name__ == "__main__":
    main()
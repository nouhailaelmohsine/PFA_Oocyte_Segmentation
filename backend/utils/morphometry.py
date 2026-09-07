"""
morphometry.py
=========================================================
Calcul de mesures morphométriques à partir d'un masque de
segmentation multiclasses d'ovocyte.

Classes :
    0 : Background
    1 : OOP  (Ooplasme / Cytoplasme)
    2 : PVS  (Espace Périvitellin)
    3 : ZP   (Zona Pellucida)
    4 : PBI  (Corps Polaire)

Toutes les mesures sont calculées en pixels. Si `pixel_size_um`
est fourni (taille d'un pixel en micromètres), les mesures sont
aussi converties en unités réelles (µm, µm²).
"""

import numpy as np
from scipy import ndimage

CLASS_NAMES = {
    0: "Background",
    1: "OOP (Ooplasme)",
    2: "PVS (Espace Périvitellin)",
    3: "ZP (Zona Pellucida)",
    4: "PBI (Corps Polaire)",
}


# ============================================================
# Helpers géométriques
# ============================================================

def _equivalent_diameter(area_px):
    """Diamètre du cercle ayant la même aire qu'une région (en pixels)."""
    if area_px <= 0:
        return 0.0
    return float(2 * np.sqrt(area_px / np.pi))


def _ring_thickness(ring_mask):
    """
    Estime l'épaisseur moyenne d'un anneau (ZP, PVS) à partir de la
    transformée de distance : pour chaque pixel de l'anneau, la
    distance au bord le plus proche donne une estimation locale de
    la demi-épaisseur. L'épaisseur moyenne vaut donc environ
    2 * (distance moyenne).

    Remarque : c'est une approximation raisonnable pour un anneau
    globalement circulaire et d'épaisseur régulière — elle sous-
    estime légèrement l'épaisseur si l'anneau est très irrégulier.
    """
    if ring_mask.sum() == 0:
        return 0.0
    dist = ndimage.distance_transform_edt(ring_mask)
    return float(2 * dist[ring_mask > 0].mean())


# ============================================================
# Statistiques par classe (pixels + pourcentage)
# ============================================================

def class_percentages(mask, num_classes=5):
    """
    Retourne, pour chaque classe, le nombre de pixels et le
    pourcentage par rapport à l'image totale.
    (équivalent aux stats déjà affichées par predict.py de DeepLabV3+)
    """
    total = mask.size
    stats = {}
    for cls in range(num_classes):
        name = CLASS_NAMES.get(cls, f"Classe {cls}")
        pixels = int(np.sum(mask == cls))
        stats[name] = {
            "pixels": pixels,
            "percentage": round(pixels / total * 100, 2),
        }
    return stats


# ============================================================
# Mesures morphométriques complètes
# ============================================================

def compute_gv_measures(mask, gv_class=5, pixel_size_um=None):
    import cv2
    import numpy as np

    # Extraction du masque binaire de la GV
    gv_binary = (mask == gv_class).astype(np.uint8)
    contours, _ = cv2.findContours(gv_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {
            "has_gv": False,
            "aire_px2": 0.0,
            "diametre_equivalent_px": 0.0,
            "diametre_equivalent_um": 0.0,
        }

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    # Réduction du seuil de bruit (ex: 5 pixels au lieu de 50) pour capter les petits masques GV
    if area < 5:
        return {
            "has_gv": False,
            "aire_px2": 0.0,
            "diametre_equivalent_px": 0.0,
            "diametre_equivalent_um": 0.0,
        }

    diameter_px = float(np.sqrt(4 * area / np.pi))
    diameter_um = round(diameter_px * pixel_size_um, 2) if pixel_size_um else 0.0

    return {
        "has_gv": True,
        "aire_px2": round(float(area), 2),
        "diametre_equivalent_px": round(diameter_px, 2),
        "diametre_equivalent_um": diameter_um,
    }


def compute_morphometry(mask, pixel_size_um=None):
    oop_mask = (mask == 1)
    pvs_mask = (mask == 2)
    zp_mask  = (mask == 3)
    pbi_mask = (mask == 4)

    oocyte_mask = mask > 0  # Tout sauf le fond

    areas_px = {
        "Ovocyte (total)": int(oocyte_mask.sum()),
        "OOP (Ooplasme)":  int(oop_mask.sum()),
        "PVS":             int(pvs_mask.sum()),
        "ZP":              int(zp_mask.sum()),
        "PBI":             int(pbi_mask.sum()),
    }

    results = {
        "areas_px": areas_px,
        "diameter_oocyte_px":   _equivalent_diameter(areas_px["Ovocyte (total)"]),
        "diameter_ooplasme_px": _equivalent_diameter(areas_px["OOP (Ooplasme)"]),
        "diameter_pbi_px":      _equivalent_diameter(areas_px["PBI"]),
        "zp_thickness_px":      _ring_thickness(zp_mask),
        "pvs_thickness_px":     _ring_thickness(pvs_mask),
    }

    if pixel_size_um is not None:
        px2 = pixel_size_um ** 2
        results["areas_um2"] = {k: round(v * px2, 2) for k, v in areas_px.items()}
        results["diameter_oocyte_um"]   = round(results["diameter_oocyte_px"]   * pixel_size_um, 2)
        results["diameter_ooplasme_um"] = round(results["diameter_ooplasme_px"] * pixel_size_um, 2)
        results["diameter_pbi_um"]      = round(results["diameter_pbi_px"]      * pixel_size_um, 2)
        results["zp_thickness_um"]      = round(results["zp_thickness_px"]      * pixel_size_um, 2)
        results["pvs_thickness_um"]     = round(results["pvs_thickness_px"]     * pixel_size_um, 2)

    # VÉRIFICATION : Si votre modèle renvoie la GV sur la classe 5 (ou 4), adaptez gv_class ici
    # Si le masque violet dans l'image est la valeur 5 :
    gv_stats = compute_gv_measures(mask, gv_class=5, pixel_size_um=pixel_size_um)

    # Si la classe 5 n'est pas présente mais qu'une classe GV dédiée existe (ex: 4), décommentez ceci :
    # if not gv_stats["has_gv"]:
    #     gv_stats = compute_gv_measures(mask, gv_class=4, pixel_size_um=pixel_size_um)

    results["has_gv"] = gv_stats["has_gv"]
    results["diameter_gv_px"] = gv_stats["diametre_equivalent_px"]
    results["diameter_gv_um"] = gv_stats["diametre_equivalent_um"]

    return results


def format_morphometry_text(morpho, pixel_size_um=None):
    unit_len = "µm" if pixel_size_um else "px"
    gv_val = morpho['diameter_gv_um'] if pixel_size_um else morpho['diameter_gv_px']

    lines = [
        f"Diamètre ovocyte   : {morpho['diameter_oocyte_px' if not pixel_size_um else 'diameter_oocyte_um']:.1f} {unit_len}",
        f"Diamètre ooplasme  : {morpho['diameter_ooplasme_px' if not pixel_size_um else 'diameter_ooplasme_um']:.1f} {unit_len}",
        f"Épaisseur ZP       : {morpho['zp_thickness_px' if not pixel_size_um else 'zp_thickness_um']:.1f} {unit_len}",
        f"Largeur PVS        : {morpho['pvs_thickness_px' if not pixel_size_um else 'pvs_thickness_um']:.1f} {unit_len}",
        f"Diamètre PBI       : {morpho['diameter_pbi_px' if not pixel_size_um else 'diameter_pbi_um']:.1f} {unit_len}",
        f"Diamètre GV        : {gv_val:.1f} {unit_len}" if morpho.get("has_gv") else f"Diamètre GV        : N/A",
    ]
    return "\n".join(lines)
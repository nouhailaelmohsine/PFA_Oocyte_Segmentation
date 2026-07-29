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

def compute_morphometry(mask, pixel_size_um=None):
    """
    Calcule les mesures morphométriques d'un masque multiclasses.

    Parameters
    ----------
    mask : ndarray (H, W)
        Masque prédit (ou ground truth), valeurs entières 0-4.
    pixel_size_um : float, optional
        Taille d'un pixel en micromètres (ex: 0.75). Si None,
        seules les mesures en pixels sont retournées.

    Returns
    -------
    dict avec :
        areas_px               : aire de chaque région (pixels)
        diameter_oocyte_px      : diamètre équivalent de l'ovocyte entier
        diameter_ooplasme_px    : diamètre équivalent de l'ooplasme (OOP)
        diameter_pbi_px         : diamètre équivalent du corps polaire
        zp_thickness_px         : épaisseur moyenne de la zone pellucide
        pvs_thickness_px        : largeur moyenne de l'espace périvitellin
        (+ équivalents en µm / µm² si pixel_size_um est fourni)
    """

    oop_mask = (mask == 1)
    pvs_mask = (mask == 2)
    zp_mask  = (mask == 3)
    pbi_mask = (mask == 4)

    oocyte_mask = mask > 0  # tout sauf le fond (OOP + PVS + ZP + PBI)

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

    return results


def format_morphometry_text(morpho, pixel_size_um=None):
    """
    Formatte les résultats de compute_morphometry() en texte lisible,
    prêt à être affiché sur une figure ou imprimé dans la console.
    """
    unit_len = "µm" if pixel_size_um else "px"
    suffix = "_um" if pixel_size_um else "_px"

    lines = [
        f"Diamètre ovocyte   : {morpho['diameter_oocyte_px' if not pixel_size_um else 'diameter_oocyte_um']:.1f} {unit_len}",
        f"Diamètre ooplasme  : {morpho['diameter_ooplasme_px' if not pixel_size_um else 'diameter_ooplasme_um']:.1f} {unit_len}",
        f"Épaisseur ZP       : {morpho['zp_thickness_px' if not pixel_size_um else 'zp_thickness_um']:.1f} {unit_len}",
        f"Largeur PVS        : {morpho['pvs_thickness_px' if not pixel_size_um else 'pvs_thickness_um']:.1f} {unit_len}",
        f"Diamètre PBI       : {morpho['diameter_pbi_px' if not pixel_size_um else 'diameter_pbi_um']:.1f} {unit_len}",
    ]
    return "\n".join(lines)
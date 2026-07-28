"""
morphometrics.py
================
Calcul de mesures morphométriques à partir d'un masque de segmentation d'ovocyte.

Compatible avec les masques produits par UNet++, DeepLabV3+ et SegFormer, à
condition de fournir un `class_map` (dict) qui associe un rôle biologique aux
indices de classe utilisés par CE modèle précis. C'est nécessaire car l'ordre
des classes n'est pas forcément le même d'un script à l'autre (ex: dans ton
UNet++, PVS = classe 3 et ZP = classe 2, alors que dans ton DeepLabV3+ c'est
l'inverse).

Mesures produites :
  - Aire de chaque région (px² et µm² si une échelle est fournie)
  - Diamètre équivalent (à partir de l'aire, comme si la région était un disque)
  - Grand axe (longueur du plus grand axe de l'ellipse équivalente)
  - Épaisseur moyenne (pour les régions en forme d'anneau : ZP, PVS)
  - Diamètre de l'ovocyte entier (union OOP + PVS + ZP, hors corps polaire)
"""

import numpy as np
from skimage import measure


def _class_mask(mask, class_ids):
    """Retourne un masque binaire regroupant une ou plusieurs classes."""
    if isinstance(class_ids, int):
        class_ids = [class_ids]
    return np.isin(mask, class_ids)


def _region_props(binary_mask):
    """
    Renvoie les regionprops de la plus grande composante connexe du masque
    binaire (permet d'ignorer les petits faux positifs isolés du modèle).
    """
    labeled = measure.label(binary_mask)
    if labeled.max() == 0:
        return None
    props = measure.regionprops(labeled)
    return max(props, key=lambda p: p.area)


def _equivalent_diameter(props):
    # Le nom de l'attribut a changé selon les versions de scikit-image
    return getattr(props, "equivalent_diameter_area", None) or props.equivalent_diameter


def _major_axis_length(props):
    # Le nom de l'attribut a changé selon les versions de scikit-image
    val = getattr(props, "axis_major_length", None)
    return val if val is not None else props.major_axis_length


def _ring_thickness(props):
    """
    Épaisseur moyenne d'une région en forme d'anneau (ZP, PVS...).
    Approximation classique pour une bande fine et régulière :
        épaisseur ≈ 2 * Aire / Périmètre
    """
    if props is None or props.perimeter == 0:
        return 0.0
    return 2 * props.area / props.perimeter


def compute_morphometrics(mask, class_map, pixel_size_um=None):
    """
    Calcule les mesures morphométriques à partir d'un masque de segmentation.

    Args:
        mask          : numpy array HxW, valeurs = indices de classe prédits.
        class_map     : dict associant un rôle biologique à un ou plusieurs
                        indices de classe du modèle utilisé. Clés reconnues
                        (toutes optionnelles, seules celles présentes sont
                        calculées) :
                            "ooplasme"        -> int ou liste d'int
                            "zone_pellucide"  -> int ou liste d'int
                            "perivitellin"    -> int ou liste d'int
                            "corps_polaire"   -> int ou liste d'int
        pixel_size_um : taille d'un pixel en micromètres (ex: 0.75). Si None,
                        seules les mesures en pixels sont renvoyées.

    Returns:
        dict structuré par région, avec aire, diamètre équivalent, grand axe,
        et épaisseur moyenne (pour ZP / PVS). Contient aussi une entrée
        "ovocyte_entier" pour la mesure globale.
    """
    results = {}
    scale = pixel_size_um if pixel_size_um else 1.0
    unit = "um" if pixel_size_um else "px"

    for role, ids in class_map.items():
        binary = _class_mask(mask, ids)
        props = _region_props(binary)

        if props is None:
            results[role] = None
            continue

        equiv_diam_px = _equivalent_diameter(props)
        is_ring = role in ("zone_pellucide", "perivitellin")

        entry = {
            "aire_px2": int(props.area),
            f"aire_{unit}2": round(props.area * scale ** 2, 2),
        }

        if is_ring:
            # Pour un anneau (ZP, PVS), le "grand axe" issu des moments
            # d'ellipse n'a pas de sens physique (il peut dépasser la
            # taille de l'image). La mesure utile ici est l'épaisseur.
            th_px = _ring_thickness(props)
            entry["epaisseur_moyenne_px"] = round(th_px, 2)
            entry[f"epaisseur_moyenne_{unit}"] = round(th_px * scale, 2)
        else:
            major_px = _major_axis_length(props)
            entry["diametre_equivalent_px"] = round(equiv_diam_px, 2)
            entry[f"diametre_equivalent_{unit}"] = round(equiv_diam_px * scale, 2)
            entry["grand_axe_px"] = round(major_px, 2)
            entry[f"grand_axe_{unit}"] = round(major_px * scale, 2)

        results[role] = entry

    # --- Ovocyte entier : union de toutes les régions hors corps polaire ---
    non_bg_ids = []
    for role, ids in class_map.items():
        if role == "corps_polaire":
            continue
        non_bg_ids.extend([ids] if isinstance(ids, int) else ids)

    if non_bg_ids:
        binary_oocyte = _class_mask(mask, non_bg_ids)
        props = _region_props(binary_oocyte)
        if props is not None:
            equiv_diam_px = _equivalent_diameter(props)
            results["ovocyte_entier"] = {
                "aire_px2": int(props.area),
                f"aire_{unit}2": round(props.area * scale ** 2, 2),
                "diametre_equivalent_px": round(equiv_diam_px, 2),
                f"diametre_equivalent_{unit}": round(equiv_diam_px * scale, 2),
                "grand_axe_px": round(_major_axis_length(props), 2),
                f"grand_axe_{unit}": round(_major_axis_length(props) * scale, 2),
            }
        else:
            results["ovocyte_entier"] = None

    return results


def print_morphometrics(results):
    """Affiche les résultats de façon lisible dans la console."""
    print("\n📏 Mesures morphométriques :")
    for role, data in results.items():
        label = role.replace("_", " ").capitalize()
        if data is None:
            print(f"  - {label} : non détecté")
            continue
        print(f"  - {label} :")
        for k, v in data.items():
            print(f"      {k:30s} : {v}")
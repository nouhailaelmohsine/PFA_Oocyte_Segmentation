"""
quality_score.py
=========================================================
Calcule un score de qualité clinique (/10) et un statut à
partir des mesures morphométriques.

Les seuils ci-dessous sont des valeurs indicatives basées sur
la littérature générale sur l'ovocyte MII — à faire valider
par votre encadrant/référent médical avant toute utilisation
réelle. Ils sont volontairement centralisés ici pour être
faciles à ajuster.
"""

# ============================================================
# Seuils cliniques (à ajuster avec votre encadrant)
# ============================================================

THRESHOLDS = {
    "diameter_oocyte_um": (110, 130),   # (min, max) normal
    "zp_thickness_um":    (13, 20),
    "pvs_thickness_um":   (5, 15),
}

MIN_OOP_AREA_UM2 = 8500  # surface minimale attendue de l'ooplasme


def _in_range(value, bounds):
    if value is None:
        return None  # inconnu (pas d'échelle pixel->µm fournie)
    lo, hi = bounds
    return lo <= value <= hi


def compute_quality_score(measures: dict, areas_um2: dict = None):
    """
    Parameters
    ----------
    measures : dict
        Sortie de morphometry.compute_morphometry() (doit contenir
        les clés *_um si une échelle pixel_size_um a été fournie).
    areas_um2 : dict, optional
        Sortie de morphometry.compute_morphometry()["areas_um2"].

    Returns
    -------
    dict avec "score" (float /10), "status" (str),
    "recommendation" (str), "flags" (dict de booléens par critère)
    """

    flags = {}
    checks = []

    # --- Diamètre ovocyte ---
    d = measures.get("diameter_oocyte_um")
    ok = _in_range(d, THRESHOLDS["diameter_oocyte_um"])
    if ok is not None:
        flags["diameter_normal"] = ok
        checks.append(ok)

    # --- Épaisseur ZP ---
    zp = measures.get("zp_thickness_um")
    ok = _in_range(zp, THRESHOLDS["zp_thickness_um"])
    if ok is not None:
        flags["zp_normal"] = ok
        checks.append(ok)

    # --- Largeur PVS ---
    pvs = measures.get("pvs_thickness_um")
    ok = _in_range(pvs, THRESHOLDS["pvs_thickness_um"])
    if ok is not None:
        flags["pvs_normal"] = ok
        checks.append(ok)

    # --- Surface ooplasme ---
    if areas_um2 is not None:
        oop_area = areas_um2.get("OOP (Ooplasme)")
        if oop_area is not None:
            ok = oop_area >= MIN_OOP_AREA_UM2
            flags["ooplasme_surface_normal"] = ok
            checks.append(ok)

    # --- Présence du corps polaire ---
    pbi_diam = measures.get("diameter_pbi_um") or measures.get("diameter_pbi_px")
    pbi_present = bool(pbi_diam and pbi_diam > 0)
    flags["corps_polaire_present"] = pbi_present
    checks.append(pbi_present)

    # --- Score final ---
    if len(checks) == 0:
        # Aucune échelle pixel->µm fournie : impossible d'évaluer cliniquement
        return {
            "score": None,
            "status": "Non évaluable (échelle pixel/µm manquante)",
            "recommendation": "Fournir la taille du pixel (µm) pour une évaluation clinique.",
            "flags": flags,
        }

    ratio = sum(checks) / len(checks)
    score = round(ratio * 10, 1)

    if score >= 8:
        status = "MATURE (stade MII confirmé)"
        recommendation = "Éligible pour ICSI — priorité haute"
    elif score >= 5:
        status = "MATURE — à vérifier"
        recommendation = "Éligible sous réserve d'un second avis embryologiste"
    else:
        status = "Anomalies morphométriques détectées"
        recommendation = "Non recommandé sans validation manuelle approfondie"

    return {
        "score": score,
        "status": status,
        "recommendation": recommendation,
        "flags": flags,
    }
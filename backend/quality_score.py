"""
quality_score.py
=========================================================
Calcul d'un score clinique (/10) basé sur les mesures
morphométriques.

Le score ne détermine PAS la maturité (MII, MI, GV).
Il indique uniquement la qualité morphologique.

La classification de maturité sera faite séparément.
"""

# ==========================================================
# Seuils (à adapter selon le microscope et la littérature)
# ==========================================================

THRESHOLDS = {
    "diameter_oocyte_um": (110, 130),
    "zp_thickness_um": (13, 20),
    "pvs_thickness_um": (5, 15),
}

MIN_OOPLASM_AREA = 8500

# poids (total = 10)

WEIGHTS = {
    "diameter": 3,
    "zp": 2,
    "pvs": 2,
    "ooplasm": 2,
    "polar_body": 1,
}


def _inside(value, interval):
    if value is None:
        return None

    low, high = interval
    return low <= value <= high


def compute_quality_score(measures, areas_um2=None):

    score = 0.0

    max_score = sum(WEIGHTS.values())

    flags = {}

    # -------------------------------------------------------
    # Diamètre ovocyte
    # -------------------------------------------------------

    diameter = measures.get("diameter_oocyte_um")

    ok = _inside(
        diameter,
        THRESHOLDS["diameter_oocyte_um"]
    )

    if ok is not None:

        flags["diameter_normal"] = ok

        if ok:
            score += WEIGHTS["diameter"]

    # -------------------------------------------------------
    # ZP
    # -------------------------------------------------------

    zp = measures.get("zp_thickness_um")

    ok = _inside(
        zp,
        THRESHOLDS["zp_thickness_um"]
    )

    if ok is not None:

        flags["zp_normal"] = ok

        if ok:
            score += WEIGHTS["zp"]

    # -------------------------------------------------------
    # PVS
    # -------------------------------------------------------

    pvs = measures.get("pvs_thickness_um")

    ok = _inside(
        pvs,
        THRESHOLDS["pvs_thickness_um"]
    )

    if ok is not None:

        flags["pvs_normal"] = ok

        if ok:
            score += WEIGHTS["pvs"]

    # -------------------------------------------------------
    # Surface ooplasme
    # -------------------------------------------------------

    if areas_um2 is not None:

        area = areas_um2.get("OOP (Ooplasme)")

        if area is not None:

            ok = area >= MIN_OOPLASM_AREA

            flags["ooplasm_area_normal"] = ok

            if ok:
                score += WEIGHTS["ooplasm"]

    # -------------------------------------------------------
    # Corps polaire
    # -------------------------------------------------------

    pbi = (
        measures.get("diameter_pbi_um")
        or measures.get("diameter_pbi_px")
    )

    has_pbi = pbi is not None and pbi > 0

    flags["polar_body_present"] = has_pbi

    if has_pbi:
        score += WEIGHTS["polar_body"]

    # -------------------------------------------------------
    # Cas où aucune mesure µm n'est disponible
    # -------------------------------------------------------

    if (
    measures.get("diameter_oocyte_um") is None
    and measures.get("zp_thickness_um") is None
    and measures.get("pvs_thickness_um") is None
    ):

        return {
            "score": None,
            "status": "Non évaluable",
            "recommendation": (
                "Renseigner pixel_size_um pour obtenir "
                "une évaluation clinique."
            ),
            "flags": flags,
        }

    score = round(score, 1)

    # -------------------------------------------------------
    # Statut clinique
    # -------------------------------------------------------

    if score >= 9:

        status = "Excellente qualité"

        recommendation = (
            "Morphologie compatible avec un ovocyte de très bonne qualité."
        )

    elif score >= 7:

        status = "Bonne qualité"

        recommendation = (
            "Morphologie globalement normale."
        )

    elif score >= 5:

        status = "Qualité moyenne"

        recommendation = (
            "Quelques anomalies morphologiques sont présentes."
        )

    elif score >= 3:

        status = "Faible qualité"

        recommendation = (
            "Plusieurs anomalies morphologiques détectées."
        )

    else:

        status = "Très faible qualité"

        recommendation = (
            "Analyse manuelle fortement recommandée."
        )

    return {

        "score": score,

        "status": status,

        "recommendation": recommendation,

        "flags": flags,

    }
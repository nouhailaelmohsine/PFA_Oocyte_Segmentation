"""
quality_score.py
=========================================================
Calcul d'un score clinique (/10) basé sur les mesures
morphométriques.

Le score ne détermine PAS la maturité (MII, MI, GV).
Il indique uniquement la qualité morphologique.

La classification de maturité est faite séparément (classification.py).

⚠️ Correctifs successifs :
  1. Le critère de diamètre comparait "diameter_oocyte_um" (diamètre
     total, ~150-220 µm) à une plage pensée pour le cytoplasme seul
     (110-130 µm) → corrigé en utilisant "diameter_ooplasme_um".
  2. Chaque critère était TOUT OU RIEN → remplacé par un score DÉGRESSIF
     (points pleins dans la plage idéale, décroissance linéaire dans une
     marge de tolérance, zéro au-delà).
  3. Ajout d'une liste "anomalies" : texte lisible par critère hors
     plage normale, avec la valeur mesurée, la plage attendue et
     l'écart chiffré — sert à justifier le score dans le rapport PDF
     et le frontend, au lieu d'un chiffre sans explication.
"""

# ==========================================================
# Seuils (µm) — plage idéale, à adapter selon le microscope et la
# littérature
# ==========================================================

THRESHOLDS = {
    # Diamètre du cytoplasme (ooplasme), PAS le diamètre total de
    # l'ovocyte (qui inclut ZP + PVS et est mécaniquement plus grand).
    "diameter_ooplasme_um": (100, 130),
    "zp_thickness_um": (13, 20),
    "pvs_thickness_um": (5, 15),
}

# Libellés lisibles pour les messages d'anomalie
LABELS = {
    "diameter_ooplasme_um": "Diamètre de l'ooplasme",
    "zp_thickness_um": "Épaisseur de la zone pellucide (ZP)",
    "pvs_thickness_um": "Largeur de l'espace périvitellin (PVS)",
    "ooplasm_area_um2": "Surface de l'ooplasme",
}

# Marge de tolérance (µm) de part et d'autre de la plage idéale, dans
# laquelle le score décroît linéairement au lieu de tomber à zéro
# d'un coup. Une valeur à "marge" µm de la plage vaut 0 point ; une
# valeur juste à la limite de la plage garde (presque) tous ses points.
MARGINS = {
    "diameter_ooplasme_um": 20,
    "zp_thickness_um": 6,
    "pvs_thickness_um": 6,
}

MIN_OOPLASM_AREA = 8500
# Marge de tolérance pour la surface (µm²) : en dessous de
# MIN_OOPLASM_AREA - OOPLASM_AREA_MARGIN, le critère vaut 0.
OOPLASM_AREA_MARGIN = 1500

# poids (total = 10)

WEIGHTS = {
    "diameter": 3,
    "zp": 2,
    "pvs": 2,
    "ooplasm": 2,
    "polar_body": 1,
}


def _inside(value, interval):
    """Test binaire strict — conservé pour les 'flags' affichés dans le rapport."""
    if value is None:
        return None

    low, high = interval
    return low <= value <= high


def _graduated_score(value, interval, margin):
    """
    Renvoie une fraction entre 0.0 et 1.0 :
      - 1.0 si value est dans [low, high] (plage idéale)
      - décroît linéairement jusqu'à 0.0 à mesure que value s'éloigne
        de la plage, jusqu'à une distance = margin
      - 0.0 au-delà de cette marge
    Renvoie None si value est None (mesure indisponible).
    """
    if value is None:
        return None

    low, high = interval

    if low <= value <= high:
        return 1.0

    distance = (low - value) if value < low else (value - high)

    if margin <= 0:
        return 0.0

    fraction = 1.0 - (distance / margin)
    return max(0.0, fraction)


def _describe_anomaly(key, value, interval, unit="µm"):
    """
    Construit un message lisible pour un critère hors plage normale.
    Renvoie None si la valeur est absente ou dans la plage.
    """
    if value is None:
        return None

    low, high = interval

    if low <= value <= high:
        return None

    label = LABELS.get(key, key)

    if value < low:
        diff = low - value
        return (
            f"{label} : {value:.1f} {unit} — en dessous de la plage normale "
            f"({low}-{high} {unit}), écart de {diff:.1f} {unit}."
        )
    else:
        diff = value - high
        return (
            f"{label} : {value:.1f} {unit} — au-dessus de la plage normale "
            f"({low}-{high} {unit}), écart de {diff:.1f} {unit}."
        )


def compute_quality_score(measures, areas_um2=None):

    score = 0.0

    max_score = sum(WEIGHTS.values())

    flags = {}
    anomalies = []

    # -------------------------------------------------------
    # Diamètre de l'ooplasme (cytoplasme)
    # -------------------------------------------------------

    diameter = measures.get("diameter_ooplasme_um")

    ok = _inside(diameter, THRESHOLDS["diameter_ooplasme_um"])
    fraction = _graduated_score(
        diameter, THRESHOLDS["diameter_ooplasme_um"], MARGINS["diameter_ooplasme_um"]
    )

    if ok is not None:
        flags["diameter_normal"] = ok
        score += WEIGHTS["diameter"] * fraction
        msg = _describe_anomaly("diameter_ooplasme_um", diameter, THRESHOLDS["diameter_ooplasme_um"])
        if msg:
            anomalies.append(msg)

    # -------------------------------------------------------
    # ZP
    # -------------------------------------------------------

    zp = measures.get("zp_thickness_um")

    ok = _inside(zp, THRESHOLDS["zp_thickness_um"])
    fraction = _graduated_score(zp, THRESHOLDS["zp_thickness_um"], MARGINS["zp_thickness_um"])

    if ok is not None:
        flags["zp_normal"] = ok
        score += WEIGHTS["zp"] * fraction
        msg = _describe_anomaly("zp_thickness_um", zp, THRESHOLDS["zp_thickness_um"])
        if msg:
            anomalies.append(msg)

    # -------------------------------------------------------
    # PVS
    # -------------------------------------------------------

    pvs = measures.get("pvs_thickness_um")

    ok = _inside(pvs, THRESHOLDS["pvs_thickness_um"])
    fraction = _graduated_score(pvs, THRESHOLDS["pvs_thickness_um"], MARGINS["pvs_thickness_um"])

    if ok is not None:
        flags["pvs_normal"] = ok
        score += WEIGHTS["pvs"] * fraction
        msg = _describe_anomaly("pvs_thickness_um", pvs, THRESHOLDS["pvs_thickness_um"])
        if msg:
            anomalies.append(msg)

    # -------------------------------------------------------
    # Surface ooplasme
    # -------------------------------------------------------

    if areas_um2 is not None:

        area = areas_um2.get("OOP (Ooplasme)")

        if area is not None:

            ok = area >= MIN_OOPLASM_AREA
            flags["ooplasm_area_normal"] = ok

            if area >= MIN_OOPLASM_AREA:
                fraction = 1.0
            else:
                distance = MIN_OOPLASM_AREA - area
                fraction = max(0.0, 1.0 - distance / OOPLASM_AREA_MARGIN)
                anomalies.append(
                    f"{LABELS['ooplasm_area_um2']} : {area:.0f} µm² — en dessous du "
                    f"minimum attendu ({MIN_OOPLASM_AREA} µm²), écart de "
                    f"{distance:.0f} µm²."
                )

            score += WEIGHTS["ooplasm"] * fraction

    # -------------------------------------------------------
    # Corps polaire (présence/absence : reste tout ou rien, ça a du sens ici)
    # Absence non comptée comme "anomalie" morphologique : ça indique
    # simplement un stade MI/GV, pas un défaut de qualité.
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
        measures.get("diameter_ooplasme_um") is None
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
            "anomalies": anomalies,
        }

    score = round(min(score, max_score), 1)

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
        recommendation = "Morphologie globalement normale."

    elif score >= 5:

        status = "Qualité moyenne"
        recommendation = "Quelques anomalies morphologiques sont présentes."

    elif score >= 3:

        status = "Faible qualité"
        recommendation = "Plusieurs anomalies morphologiques détectées."

    else:

        status = "Très faible qualité"
        recommendation = "Analyse manuelle fortement recommandée."

    return {

        "score": score,

        "status": status,

        "recommendation": recommendation,

        "flags": flags,

        "anomalies": anomalies,

    }
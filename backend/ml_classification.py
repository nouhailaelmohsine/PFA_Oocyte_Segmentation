"""
ml_classification.py
=========================================================
Classification automatique du stade ovocytaire par un modèle
RandomForest entraîné sur les mesures morphométriques annotées
manuellement (voir train_classifier.py / outputs/features_to_label.csv).

Remplace la classification par règles (classification.py) dès que
le modèle entraîné (outputs/checkpoints/*.pkl) est disponible.

Tant que ces fichiers n'ont pas été poussés par le binôme (ou après
un "git pull" chez vous), ce module bascule automatiquement sur
l'ancienne classification par règles, pour ne jamais casser l'API.

Point d'entrée : classify_oocyte(measures, class_stats) — signature
et format de retour identiques à l'ancienne fonction, donc aucun
autre fichier que main.py (un seul import) n'a besoin de changer.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from classification import classify_oocyte as classify_oocyte_rules

logger = logging.getLogger(__name__)

MODEL_PATH = Path("checkpoints/random_forest_classifier.pkl")
ENCODER_PATH = Path("checkpoints/label_encoder.pkl")

# Ordre EXACT des features utilisé lors de l'entraînement
# (voir FEATURES dans train_classifier.py). Ne pas modifier cet ordre
# sans réentraîner le modèle : un RandomForest est sensible à la
# position des colonnes en entrée de predict().
FEATURE_ORDER = [
    "diameter_oocyte_px",
    "diameter_ooplasm_px",
    "zp_thickness_px",
    "pvs_thickness_px",
    "pbi_diameter_px",
    "pbi_present",
]

# Un corps polaire réel mesure généralement ~25-40 px de diamètre dans ce
# pipeline. En dessous de ce seuil, un diamètre > 0 px provient très
# probablement d'un artefact de segmentation (quelques pixels isolés
# mal classés) plutôt que d'un véritable corps polaire, et ne doit donc
# pas être traité comme "PBI présent" par le classifieur — sans ce
# garde-fou, un simple bruit de segmentation suffit à faire basculer la
# classification vers MII à tort (le PBI pèse ~54% de la décision du
# modèle). Seuil volontairement conservateur : bien en dessous de la
# taille réelle d'un PBI (~30 px), pour ne jamais filtrer une vraie
# détection.
MIN_PBI_DIAMETER_PX = 5

# Libellés plus explicites pour l'affichage clinique (le modèle a été
# entraîné sur les codes courts MII / MI / GV / DEG).
LABEL_DISPLAY = {
    "MII": "MII probable",
    "MI": "MI probable",
    "GV": "GV probable",
    "DEG": "Dégénéré",
}

_model = None
_encoder = None

if MODEL_PATH.exists() and ENCODER_PATH.exists():
    try:
        _model = joblib.load(MODEL_PATH)
        _encoder = joblib.load(ENCODER_PATH)
        logger.info(
            "Classification : modèle RandomForest chargé (%d classes : %s).",
            len(_encoder.classes_), list(_encoder.classes_),
        )
    except Exception as exc:
        logger.warning(
            "Classification : échec du chargement du modèle RandomForest "
            "(%s). Bascule sur la classification par règles.", exc,
        )
        _model = None
        _encoder = None
else:
    logger.warning(
        "Classification : modèle RandomForest introuvable (%s). "
        "Classification par règles utilisée en attendant l'entraînement "
        "(python train_classifier.py, puis push de outputs/checkpoints/).",
        MODEL_PATH,
    )


def _build_feature_vector(measures: dict) -> pd.DataFrame:
    """
    Convertit measures_flat (noms utilisés dans main.py, ex.
    "diameter_ooplasme_px" avec un e, "diameter_pbi_px") vers le
    vecteur de features attendu par le modèle (noms du CSV
    d'entraînement, ex. "diameter_ooplasm_px" sans e,
    "pbi_diameter_px"). Les deux jeux de noms diffèrent légèrement :
    cette fonction est le SEUL endroit où cette conversion doit être
    faite.

    Retourne un DataFrame (et non un simple array) car le modèle a
    été entraîné avec des noms de colonnes (pandas) : le lui donner
    sous cette forme évite un warning scikit-learn et évite tout
    risque d'inversion de colonnes.
    """
    diameter_pbi_px = measures.get("diameter_pbi_px") or 0.0
    pbi_present = 1 if diameter_pbi_px >= MIN_PBI_DIAMETER_PX else 0

    row = {
        "diameter_oocyte_px": measures.get("diameter_oocyte_px") or 0.0,
        "diameter_ooplasm_px": measures.get("diameter_ooplasme_px") or 0.0,
        "zp_thickness_px": measures.get("zp_thickness_px") or 0.0,
        "pvs_thickness_px": measures.get("pvs_thickness_px") or 0.0,
        "pbi_diameter_px": diameter_pbi_px,
        "pbi_present": pbi_present,
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def _build_reason(predicted_label: str, measures: dict, probabilities, classes) -> str:
    """
    Construit une justification clinique lisible, fondée sur les
    mesures réelles de l'image analysée (et non sur la méthodologie
    d'entraînement). Le corps polaire (PBI) étant de très loin la
    feature la plus discriminante du modèle (~54% de l'importance
    totale, voir train_classifier.py), la justification s'articule
    prioritairement autour de sa présence ou de son absence.
    """
    diameter_pbi_um = measures.get("diameter_pbi_um")
    diameter_pbi_px = measures.get("diameter_pbi_px") or 0.0
    pbi_present = diameter_pbi_px >= MIN_PBI_DIAMETER_PX

    if pbi_present:
        pbi_value = (
            f"{diameter_pbi_um:.1f} µm" if diameter_pbi_um is not None
            else f"{diameter_pbi_px:.1f} px"
        )
        pbi_text = f"un corps polaire a été détecté (diamètre {pbi_value})"
    else:
        pbi_text = "aucun corps polaire n'a été détecté"

    if predicted_label == "MII":
        clinical = (
            f"Sur cette image, {pbi_text}. La présence du premier corps polaire est le "
            "signe caractéristique de l'achèvement de la première division "
            "méiotique, ce qui est compatible avec un stade métaphase II (MII)."
        )
    elif predicted_label == "MI":
        clinical = (
            f"Sur cette image, {pbi_text}. En l'absence de corps polaire, "
            "la classification repose ici sur les dimensions globales de "
            "l'ovocyte (diamètre, ooplasme, épaisseur de la zona pellucida "
            "et de l'espace périvitellin), un signal moins discriminant que "
            "la détection du corps polaire, d'où une confiance plus modérée "
            "pour cette classe."
        )
    elif predicted_label == "GV":
        clinical = (
            f"Sur cette image, {pbi_text}, ce qui est compatible avec un stade "
            "immature à vésicule germinale (GV). Comme pour le stade MI, "
            "cette classe est distinguée uniquement sur la base des "
            "dimensions globales de l'ovocyte en l'absence de corps polaire, "
            "un signal plus faible que la détection directe du PBI."
        )
    elif predicted_label == "DEG":
        clinical = (
            "La morphométrie mesurée (épaisseur de la zona pellucida et/ou "
            "dimensions globales) sort de la plage habituellement observée, "
            "ce qui évoque une morphologie dégénérée."
        )
    else:
        clinical = "Justification indisponible pour cette classe."

    proba_str = ", ".join(
        f"{cls} {p * 100:.0f}%"
        for cls, p in sorted(zip(classes, probabilities), key=lambda x: -x[1])
    )

    return f"{clinical} (Confiance du modèle par classe : {proba_str}.)"


def classify_oocyte(measures, class_stats=None):
    """
    Point d'entrée unique, appelé depuis main.py exactement comme
    l'ancienne fonction basée sur des règles :

        from ml_classification import classify_oocyte

    (à la place de : from classification import classify_oocyte)

    Utilise le modèle RandomForest s'il est disponible, sinon
    retombe automatiquement sur la classification par règles.
    """
    if _model is None or _encoder is None:
        return classify_oocyte_rules(measures, class_stats)

    measures = measures or {}
    X = _build_feature_vector(measures)

    predicted_idx = _model.predict(X)[0]
    predicted_label = _encoder.inverse_transform([predicted_idx])[0]

    probabilities = _model.predict_proba(X)[0]
    confidence = float(np.max(probabilities))

    reason = _build_reason(predicted_label, measures, probabilities, _encoder.classes_)

    return {
        "classification": LABEL_DISPLAY.get(predicted_label, predicted_label),
        "confidence": round(confidence, 4),
        "reason": reason,
    }
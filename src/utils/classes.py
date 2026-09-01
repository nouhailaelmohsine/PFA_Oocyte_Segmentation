"""
classes.py
============================================================
Définition centrale des classes de segmentation. Toute autre partie
du code (convert_masks.py, comparison_utils.py, ml_classification.py,
etc.) doit importer ces constantes plutôt que de redéfinir sa propre
copie — pour ne jamais risquer un décalage entre l'entraînement,
l'évaluation, et l'affichage.

Valeurs de pixel identiques à celles déjà utilisées dans
utils/comparison_utils.py (v1, 5 classes) : on ajoute uniquement GV=5
à la suite, sans renuméroter les classes existantes, pour ne casser
aucun modèle ni masque v1 déjà entraîné.

    0 : Background
    1 : OOP  (ooplasme)
    2 : PVS  (espace périvitellin)
    3 : ZP   (zona pellucida)
    4 : PBI  (corps polaire)
    5 : GV   (vésicule germinale / noyau)   <-- nouvelle classe (v2)
"""

import unicodedata

# ============================================================
# NOMBRE DE CLASSES (fond inclus)
# ============================================================

NUM_CLASSES_V1 = 5   # Background, OOP, PVS, ZP, PBI
NUM_CLASSES_V2 = 6   # + GV

# ============================================================
# NOMS DES CLASSES
# ============================================================

CLASS_NAMES = {
    0: "Background",
    1: "OOP",
    2: "PVS",
    3: "ZP",
    4: "PBI",
    5: "GV",
}

# ============================================================
# COULEURS D'AFFICHAGE (RGB)
# ============================================================

CLASS_COLORS = {
    0: (0, 0, 0),          # Background - Noir
    1: (255, 0, 0),        # OOP - Rouge
    2: (0, 255, 0),        # PVS - Vert
    3: (0, 0, 255),        # ZP  - Bleu
    4: (255, 255, 0),      # PBI - Jaune
    5: (255, 0, 255),      # GV  - Magenta (nouvelle couleur, distincte des 4 autres)
}

# ============================================================
# VALEUR DE PIXEL PAR CLASSE (utilisé par convert_masks.py)
# ============================================================

LABEL_TO_VALUE = {
    "OOP": 1,
    "PVS": 2,
    "ZP": 3,
    "PBI": 4,
    "GV": 5,
}

# ============================================================
# ORDRE DE PEINTURE DES POLYGONES (convert_masks.py)
# Le dernier peint écrase les précédents en cas de chevauchement.
# Les structures les plus petites et les plus spécifiques (PBI, GV)
# sont peintes en dernier pour ne jamais être recouvertes par une
# structure plus large qui les engloberait (typiquement OOP, qui
# peut englober la zone du noyau).
# ============================================================

PAINT_ORDER = ["ZP", "PVS", "OOP", "PBI", "GV"]


# ============================================================
# NORMALISATION DES LABELS LABELME
# ============================================================
# Les deux annotateurs n'ont pas utilisé exactement la même
# orthographe de label dans LabelMe (ex. "OOP" vs "OOP \n(Ooplasme)",
# "GV" vs "noyau", "ZP" vs "ZP(zone pellucida)"...). Un dictionnaire de
# correspondances EXACTES ne suffit pas à couvrir toutes les variantes
# possibles (accents, espaces, retours à la ligne, parenthèses).
#
# normalize_label() reconnaît donc le label par MOTS-CLÉS, après avoir
# supprimé les accents, mis en majuscules, et réduit tout espace /
# retour à la ligne à un simple espace. Retourne None si aucun
# mot-clé connu n'est trouvé (le label est alors ignoré, comme avant).
# ============================================================

def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def normalize_label(raw_label: str):
    """Reconnaît OOP/PVS/ZP/PBI/GV à partir de n'importe quelle
    variante de label LabelMe (accents, espaces, retours à la ligne,
    parenthèses...). Retourne le code canonique, ou None si non
    reconnu."""
    if not raw_label:
        return None

    # Réduit tout espace/retour à la ligne multiple à un seul espace,
    # supprime les accents, met en majuscules.
    cleaned = " ".join(raw_label.split())
    cleaned = _strip_accents(cleaned).upper()

    if cleaned.startswith("OOP") or "OOPLASME" in cleaned:
        return "OOP"
    if cleaned.startswith("PVS") or "PERIVITELLIN" in cleaned:
        return "PVS"
    if cleaned.startswith("ZP") or "PELLUCID" in cleaned:
        return "ZP"
    if cleaned.startswith("PBI") or "CORPS POLAIRE" in cleaned:
        return "PBI"
    if (
        cleaned.startswith("GV")
        or "NOYAU" in cleaned
        or "GERMINALE" in cleaned
        or "NUCLEUS" in cleaned
    ):
        return "GV"

    return None

"""
classification.py
=========================================================

Classification automatique du stade de l'ovocyte.

Avec le dataset actuel, le modèle de segmentation détecte :
- Ooplasme
- PVS
- ZP
- PBI

La vésicule germinale (GV) n'est PAS annotée dans le dataset.

La classification permet donc actuellement de :
- détecter un ovocyte compatible avec MII lorsque le PBI est présent ;
- signaler MI/GV indéterminé lorsque le PBI est absent ;
- détecter une morphologie potentiellement dégénérée ;
- éviter de donner une classification biologique non justifiée.

Résultats possibles :
- MII probable
- MI/GV indéterminé
- Dégénéré
- Indéterminé
"""


def classify_oocyte(measures, class_stats=None):

    if measures is None:
        measures = {}

    # ==========================================================
    # Récupération des mesures
    # ==========================================================

    diameter = measures.get("diameter_oocyte_um")
    zp = measures.get("zp_thickness_um")
    pvs = measures.get("pvs_thickness_um")

    pbi_um = measures.get("diameter_pbi_um")
    pbi_px = measures.get("diameter_pbi_px")

    # ==========================================================
    # Vérification des données
    # ==========================================================

    if diameter is None:

        return {
            "classification": "Indéterminé",
            "confidence": 0.0,
            "reason": "Diamètre de l'ovocyte indisponible."
        }

    # ==========================================================
    # Détection du corps polaire
    # ==========================================================

    polar_body = False

    if pbi_um is not None and pbi_um > 0:
        polar_body = True

    elif pbi_px is not None and pbi_px > 0:
        polar_body = True

    # ==========================================================
    # DÉGÉNÉRÉ
    # ==========================================================
    #
    # Cette règle reste uniquement un indicateur morphologique.
    # Elle ne constitue pas à elle seule un diagnostic biologique.
    # ==========================================================

    if zp is not None and (zp < 8 or zp > 30):

        return {
            "classification": "Dégénéré",
            "confidence": 0.70,
            "reason": (
                "Épaisseur de la zone pellucide "
                "fortement atypique."
            )
        }

    # ==========================================================
    # MII PROBABLE
    # ==========================================================
    #
    # Le PBI est actuellement la structure permettant
    # d'apporter un indice en faveur du stade MII.
    #
    # IMPORTANT :
    # On ne fixe PAS de seuil arbitraire sur le diamètre total.
    # ==========================================================

    if polar_body:

        return {
            "classification": "MII probable",
            "confidence": 0.90,
            "reason": (
                "Corps polaire détecté par le modèle de segmentation. "
                "Cette observation est compatible avec un stade MII."
            )
        }

    # ==========================================================
    # MI / GV INDÉTERMINÉ
    # ==========================================================
    #
    # Le modèle actuel ne détecte pas la vésicule germinale.
    #
    # Donc :
    #
    # PBI absent
    #       ↓
    # impossible de distinguer automatiquement MI et GV
    #
    # On ne doit PAS utiliser le diamètre pour dire :
    # diamètre < X → GV
    # diamètre > X → MI
    # ==========================================================

    return {
        "classification": "MI/GV indéterminé",
        "confidence": 0.50,
        "reason": (
            "Aucun corps polaire détecté. "
            "Le modèle actuel ne détecte pas la vésicule germinale, "
            "ce qui ne permet pas de distinguer automatiquement "
            "les stades MI et GV."
        )
    }
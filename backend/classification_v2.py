"""
classification_v2.py
=========================================================
Règles de classification v2 — MII / GV / MI / Dégénéré
Prend en charge les 6 classes de segmentation :
0: Fond, 1: OOP, 2: PVS, 3: ZP, 4: PBI, 5: GV
=========================================================
"""

def classify_oocyte_v2(morpho: dict) -> dict:
    """
    Classification déterministe v2 basée sur la présence du corps polaire (PBI) 
    et de la vésicule germinale (GV).

    Arbre de décision :
        1. Épaisseur ZP atypique (< 8 µm ou > 30 µm) -> Dégénéré
        2. PBI présent                             -> MII (Mature)
        3. GV présente (sans PBI)                  -> GV  (Immature)
        4. Ni PBI, ni GV                           -> MI  (Intermédiaire)
    """
    if not morpho:
        morpho = {}

    # Support des données sous forme de sous-dictionnaires (ex: morpho["corps_polaire"])
    # ou de dictionnaire plat (ex: morpho["has_pbi"] ou morpho["diameter_pbi_px"])
    corps_polaire = morpho.get("corps_polaire", {})
    gv_data = morpho.get("gv", {})

    # Détection PBI (avec seuil anti-bruit)
    has_pbi = False
    if isinstance(corps_polaire, dict):
        has_pbi = corps_polaire.get("has_pbi", False)
    if not has_pbi:
        pbi_px = morpho.get("diameter_pbi_px", 0.0) or 0.0
        has_pbi = morpho.get("has_pbi", False) or (pbi_px >= 5.0)

    # Détection GV (avec seuil anti-bruit)
    has_gv = False
    if isinstance(gv_data, dict):
        has_gv = gv_data.get("has_gv", False)
    if not has_gv:
        gv_px = morpho.get("diameter_gv_px", 0.0) or 0.0
        has_gv = morpho.get("has_gv", False) or (gv_px >= 5.0)

    # Récupération de l'épaisseur ZP pour l'anomalie morphologique
    zp_um = morpho.get("zp_thickness_um")

    # ==========================================================
    # ARBRE DE DÉCISION V2
    # ==========================================================

    # 1. Stade Dégénéré
    if zp_um is not None and (zp_um < 8.0 or zp_um > 30.0):
        return {
            "classification": "Dégénéré",
            "label": "Dégénéré — Qualité morphologique altérée",
            "confidence": 0.70,
            "has_pbi": has_pbi,
            "has_gv": has_gv,
            "reason": f"Épaisseur de la zone pellucide fortement atypique ({zp_um:.1f} µm)."
        }

    # 2. Stade MII (Mature)
    if has_pbi:
        return {
            "classification": "MII",
            "label": "Mature — Éligible FIV/ICSI",
            "confidence": 0.95,
            "has_pbi": True,
            "has_gv": False,
            "reason": "Présence du premier globule polaire (PBI) détectée dans l'espace périvitellin."
        }

    # 3. Stade GV (Immature)
    if has_gv:
        return {
            "classification": "GV",
            "label": "Immature — Non éligible FIV",
            "confidence": 0.90,
            "has_pbi": False,
            "has_gv": True,
            "reason": "Présence de la vésicule germinative (GV) détectée dans l'ooplasme."
        }

    # 4. Stade MI (Intermédiaire)
    return {
        "classification": "MI",
        "label": "Intermédiaire — À réévaluer",
        "confidence": 0.85,
        "has_pbi": False,
        "has_gv": False,
        "reason": "Absence simultanée du corps polaire (PBI) et de la vésicule germinative (GV)."
    }
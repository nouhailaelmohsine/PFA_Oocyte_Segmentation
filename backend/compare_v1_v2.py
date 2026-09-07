import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Imports de tes modules backend
from utils.morphometry import compute_morphometry
# Remplace par ton vrai module d'accès aux données ou ORM si besoin
# from database import get_test_dataset 


# ============================================================
# 1. Règles de classification (v1 vs v2)
# ============================================================

def classify_rules_v1(has_pbi, **kwargs):
    """Ancienne logique v1 (basée uniquement sur le PBI)."""
    return "MII" if has_pbi else "MI"


def classify_rules_v2(has_pbi, has_gv):
    """Nouvelle logique v2 déterministe."""
    if has_pbi:
        return "MII"
    if has_gv:
        return "GV"
    return "MI"


# ============================================================
# 2. Script de comparaison côte à côte
# ============================================================

def evaluate_and_compare(y_true, y_pred_v1, y_pred_v2, labels=["GV", "MI", "MII"]):
    acc_v1 = accuracy_score(y_true, y_pred_v1)
    acc_v2 = accuracy_score(y_true, y_pred_v2)

    print("\n" + "=" * 65)
    print(f" ACCURACY GLOBAL :  v1 = {acc_v1 * 100:.2f}%   |   v2 = {acc_v2 * 100:.2f}%")
    print("=" * 65)

    # Matrices de Confusion
    cm_v1 = confusion_matrix(y_true, y_pred_v1, labels=labels)
    cm_v2 = confusion_matrix(y_true, y_pred_v2, labels=labels)

    df_cm_v1 = pd.DataFrame(cm_v1, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels])
    df_cm_v2 = pd.DataFrame(cm_v2, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels])

    print("\n--- Matrice de Confusion (v1) ---")
    print(df_cm_v1)
    print("\n--- Matrice de Confusion (v2) ---")
    print(df_cm_v2)

    # Rapport Precision / Recall / F1-Score
    report_v1 = classification_report(y_true, y_pred_v1, labels=labels, output_dict=True, zero_division=0)
    report_v2 = classification_report(y_true, y_pred_v2, labels=labels, output_dict=True, zero_division=0)

    comparison_data = []
    for cls in labels:
        comparison_data.append({
            "Classe": cls,
            "Precision v1": round(report_v1[cls]["precision"], 2),
            "Precision v2": round(report_v2[cls]["precision"], 2),
            "Recall v1": round(report_v1[cls]["recall"], 2),
            "Recall v2": round(report_v2[cls]["recall"], 2),
            "F1-score v1": round(report_v1[cls]["f1-score"], 2),
            "F1-score v2": round(report_v2[cls]["f1-score"], 2),
        })

    df_compare = pd.DataFrame(comparison_data)
    print("\n--- Comparaison par classe (Precision / Recall / F1-Score) ---")
    print("=" * 65)
    print(df_compare.to_string(index=False))
    print("=" * 65 + "\n")


# ============================================================
# 3. Exécution avec données de test
# ============================================================

if __name__ == "__main__":
    # TODO: Remplace ces listes par ton dataset de validation/test réel
    # (ex: boucle sur tes masques de test et appel à compute_morphometry)
    
    y_true = ["MII", "GV", "MI", "GV", "MII", "MI"]
    
    # Exemples de détections issues des masques
    detected_pbi = [True,  False, False, False, True,  False]
    detected_gv  = [False, True,  False, True,  False, False]

    # Génération des prédictions
    y_pred_v1 = [classify_rules_v1(pbi) for pbi in detected_pbi]
    y_pred_v2 = [classify_rules_v2(pbi, gv) for pbi, gv in zip(detected_pbi, detected_gv)]

    # Calcul et affichage
    evaluate_and_compare(y_true, y_pred_v1, y_pred_v2)
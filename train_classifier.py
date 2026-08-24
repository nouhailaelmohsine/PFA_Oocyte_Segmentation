# train_classifier.py
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ── Config ────────────────────────────────────────────────────────────
CSV_PATH    = "outputs/features_to_label.csv"
MODEL_OUT   = "outputs/checkpoints/random_forest_classifier.pkl"
ENCODER_OUT = "outputs/checkpoints/label_encoder.pkl"

FEATURES = [
    "diameter_oocyte_px",
    "diameter_ooplasm_px",
    "zp_thickness_px",
    "pvs_thickness_px",
    "pbi_diameter_px",
    "pbi_present",
]

# ── Charger les données ───────────────────────────────────────────────
print(f"Chargement : {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"Total lignes : {len(df)}")

# Nettoyage : enlever les espaces, mettre en majuscules, retirer les lignes vides
df["label"] = df["label"].astype(str).str.strip().str.upper()
df = df[df["label"].isin(["MII", "MI", "GV", "DEG"])]
print(f"Lignes labellisées valides : {len(df)}")

if len(df) < 20:
    print("⚠️  Attention : très peu de données labellisées. "
          "Le modèle risque d'être peu fiable.")

print("\nDistribution des classes :")
print(df["label"].value_counts())

# ── Préparer X et y ───────────────────────────────────────────────────
X = df[FEATURES].fillna(0)
y = df["label"]

# Encoder les labels texte → nombres
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
print(f"\nClasses : {list(encoder.classes_)}")

# ── Split train/test ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded if len(df) >= 20 else None,
)
print(f"\nTrain : {len(X_train)} | Test : {len(X_test)}")

# ── Entraîner le RandomForest ─────────────────────────────────────────
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=2,
    class_weight="balanced",   # utile si les classes sont déséquilibrées
    random_state=42,
)

print("\nEntraînement du RandomForest...")
clf.fit(X_train, y_train)
print("✅ Entraînement terminé")

# ── Évaluation ────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)

print(f"\nAccuracy : {accuracy_score(y_test, y_pred):.4f}")
print("\nRapport de classification :")
print(classification_report(
    y_test, y_pred,
    target_names=encoder.classes_,
    zero_division=0,
))

print("Matrice de confusion :")
print(pd.DataFrame(
    confusion_matrix(y_test, y_pred),
    index=[f"Vrai {c}" for c in encoder.classes_],
    columns=[f"Prédit {c}" for c in encoder.classes_],
))

# ── Importance des features ───────────────────────────────────────────
importances = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nImportance des features :")
print(importances)

# ── Sauvegarder le modèle et l'encodeur ───────────────────────────────
Path(MODEL_OUT).parent.mkdir(parents=True, exist_ok=True)
joblib.dump(clf, MODEL_OUT)
joblib.dump(encoder, ENCODER_OUT)

print(f"\n✅ Modèle sauvegardé   : {MODEL_OUT}")
print(f"✅ Encodeur sauvegardé : {ENCODER_OUT}")
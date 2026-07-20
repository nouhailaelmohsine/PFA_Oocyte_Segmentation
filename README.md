# PFA_Oocyte_Segmentation

Projet PFA — Segmentation d'ovocytes par IA (imagerie médicale).

## Classes segmentées
- **ZP** — Zona Pellucida (contour externe de l'ovocyte)
- **PVS** — Espace périvitellin (anneau entre ZP et OOP)
- **OOP** — Ooplasme (cytoplasme, cercle intérieur)
- **PBI** — Premier globule polaire (petit rond)

## État actuel du projet
✅ Preprocessing & Augmentation (fonctionnel)
⏳ Conversion des masques LabelMe, dataset, modèles, entraînement — à venir

## Structure
```
data/           données brutes et prétraitées (non versionnées)
src/preprocessing/  redimensionnement, normalisation, augmentation, split, vérification alignement
src/models/      wrappers des modèles (UNet++, DeepLabV3+, SegFormer, YOLOv8-seg) — à implémenter
src/training/    boucle d'entraînement, losses, métriques — à implémenter
src/utils/       classes, conversion des masques, dataset, visualisation — à implémenter
notebooks/       exploration, prétraitement, entraînement, évaluation
configs/         hyperparamètres par modèle (.yaml)
outputs/         checkpoints, logs, prédictions (non versionnés)
```

## Installation
```bash
pip install -r requirements.txt
```

## Pipeline de prétraitement (disponible dès maintenant)

### 1. Redimensionner images + masques
```bash
python -m src.preprocessing.resize \
    --images_dir <dossier images> \
    --masks_dir  <dossier masques> \
    --out_images_dir <sortie images> \
    --out_masks_dir  <sortie masques> \
    --size 512 512
```

### 2. Split train / val / test (70 / 15 / 15)
```bash
python -m src.preprocessing.split \
    --images_dir <images prétraitées> \
    --masks_dir  <masques prétraités> \
    --out_dir    data/processed \
    --ratios 0.7 0.15 0.15
```

### 3. Vérifier l'alignement image/masque
```bash
python -m src.preprocessing.check_alignment \
    --images_dir data/processed/train/images \
    --masks_dir  data/processed/train/masks \
    --sample_out outputs/predictions/alignment_check \
    --n_samples 5
```

### 4. Augmentation
Les pipelines d'augmentation (`src/preprocessing/augmentation.py`) sont utilisés directement dans le `Dataset` PyTorch au moment de l'entraînement (flip, rotation, zoom, bruit gaussien).

## Équipe
Travail en binôme, 600 images annotées par personne (LabelMe).

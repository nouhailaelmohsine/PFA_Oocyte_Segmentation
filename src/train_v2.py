"""
train_v2.py
==========================
Entraînement UNet++ v2 — 6 classes (ajout de GV / vésicule germinale).

Différences avec train.py (v1) :
  - NUM_CLASSES = 6 (au lieu de 5)
  - DATA_DIR pointe vers le nouveau dataset (data/processed_v2), issu
    des masques régénérés par convert_masks.py, pour ne jamais
    mélanger avec le dataset v1
  - checkpoint_dir séparé (checkpoints/v2_gv/) : le modèle v1
    (checkpoints/best_unetpp.pth) n'est jamais touché
  - L'historique d'entraînement (loss, Dice, IoU... par epoch) est
    sauvegardé en JSON à la fin, pour pouvoir tracer les courbes
    d'apprentissage v1 vs v2 plus tard sans avoir à tout relancer
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

from utils.dataloader import create_dataloaders
from models.unetplusplus import UNetPlusPlus
from training.trainer import Trainer

# Ancre tous les chemins sur l'emplacement de ce script (comme
# evaluate_unet.py), pour que ça fonctionne quel que soit le dossier
# depuis lequel on lance la commande (racine du projet OU src/).
# Ce script vit dans src/, donc ROOT = dossier parent de src/.
ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")

    # -------------------------
    # Hyperparameters
    # -------------------------
    # Priorité à une copie locale rapide (/content/data/processed_v2 sur
    # Colab) si elle existe, plutôt que de lire directement depuis Drive
    # (lecture réseau très lente pour des milliers de petits fichiers).
    # Les checkpoints/historique, eux, restent sur Drive (ROOT) pour
    # être persistés même si la session Colab se déconnecte.
    LOCAL_DATA_DIR = Path("/content/data/processed_v2")
    DATA_DIR = LOCAL_DATA_DIR if LOCAL_DATA_DIR.exists() else ROOT / "data" / "processed_v2"

    BATCH_SIZE = 8
    NUM_WORKERS = 2
    LEARNING_RATE = 1e-4
    EPOCHS = 50
    NUM_CLASSES = 6                                            # <-- 5 -> 6 (ajout de GV)
    CHECKPOINT_DIR = ROOT / "checkpoints" / "v2_gv"            # <-- dossier séparé de la v1
    HISTORY_OUT = ROOT / "outputs" / "history_unetpp_v2.json"

    print(f"DATA_DIR : {DATA_DIR}")
    print(f"CHECKPOINT_DIR : {CHECKPOINT_DIR}")

    # -------------------------
    # DataLoaders
    # -------------------------
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    print(f"Train batches : {len(train_loader)}")
    print(f"Validation batches : {len(val_loader)}")
    print(f"Test batches : {len(test_loader)}")

    # -------------------------
    # Model
    # -------------------------
    model = UNetPlusPlus(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=NUM_CLASSES,
        learning_rate=LEARNING_RATE,
        checkpoint_dir=CHECKPOINT_DIR,
    )

    # -------------------------
    # Training
    # -------------------------
    history = trainer.fit(epochs=EPOCHS)

    print("\nTraining completed successfully!")

    # -------------------------
    # Sauvegarde de l'historique (pour comparaison v1/v2 plus tard)
    # -------------------------
    HISTORY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_OUT, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Historique d'entraînement sauvegardé : {HISTORY_OUT}")

    print(f"\nCheckpoint v2 : {CHECKPOINT_DIR}/best_unetpp.pth")
    print(f"Checkpoint v1 (inchangé) : {ROOT / 'checkpoints' / 'best_unetpp.pth'}")

    return history


if __name__ == "__main__":
    history = main()

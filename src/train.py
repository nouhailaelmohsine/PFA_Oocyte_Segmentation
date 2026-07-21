"""
train.py
==========================

Point d'entrée de l'entraînement du modèle UNet++.
"""

import random
import numpy as np
import torch

from utils.dataloader import create_dataloaders
from models.unetplusplus import UNetPlusPlus
from training.trainer import Trainer


# =====================================================
# Reproductibilité
# =====================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================
# Main
# =====================================================

def main():

    # -------------------------
    # Seed
    # -------------------------

    set_seed(42)

    # -------------------------
    # Device
    # -------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice : {device}")

    # -------------------------
    # Hyperparameters
    # -------------------------

    DATA_DIR = "data/processed"

    BATCH_SIZE = 8

    NUM_WORKERS = 2

    LEARNING_RATE = 1e-4

    EPOCHS = 50

    NUM_CLASSES = 5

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
    )

    # -------------------------
    # Training
    # -------------------------

    history = trainer.fit(
        epochs=EPOCHS
    )

    print("\nTraining completed successfully!")

    return history


# =====================================================
# Run
# =====================================================

if __name__ == "__main__":
    history = main()
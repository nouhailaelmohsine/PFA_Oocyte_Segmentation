"""
test.py
==========================

Évaluation du meilleur modèle UNet++ sur le jeu de test.
"""

import torch

from utils.dataloader import create_dataloaders
from models.unetplusplus import UNetPlusPlus
from training.losses import CombinedLoss
from training.metrics import SegmentationMetrics


# =====================================================
# Device
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device : {device}")

# =====================================================
# Hyperparamètres
# =====================================================

DATA_DIR = "data/processed"

BATCH_SIZE = 8

NUM_WORKERS = 2

NUM_CLASSES = 5

CHECKPOINT = "checkpoints/best_unetpp.pth"

# =====================================================
# DataLoader
# =====================================================

_, _, test_loader = create_dataloaders(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

# =====================================================
# Model
# =====================================================

model = UNetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)

model.eval()

print("Best model loaded successfully.")

# =====================================================
# Loss & Metrics
# =====================================================

criterion = CombinedLoss()

metrics = SegmentationMetrics(NUM_CLASSES)

# =====================================================
# Test
# =====================================================

running_loss = 0.0

metrics_sum = {
    "pixel_accuracy": 0.0,
    "dice": 0.0,
    "iou": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "f1_score": 0.0,
}

print("\n========== TEST ==========\n")

with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        loss = criterion(outputs, masks)

        running_loss += loss.item()

        results = metrics.compute_all(
            outputs,
            masks
        )

        for key in metrics_sum:
            metrics_sum[key] += results[key]

# =====================================================
# Moyennes
# =====================================================

test_loss = running_loss / len(test_loader)

for key in metrics_sum:
    metrics_sum[key] /= len(test_loader)

# =====================================================
# Résultats
# =====================================================

print(f"Test Loss : {test_loss:.4f}")

print(f"Dice       : {metrics_sum['dice']:.4f}")

print(f"IoU        : {metrics_sum['iou']:.4f}")

print(f"Accuracy   : {metrics_sum['pixel_accuracy']:.4f}")

print(f"Precision  : {metrics_sum['precision']:.4f}")

print(f"Recall     : {metrics_sum['recall']:.4f}")

print(f"F1 Score   : {metrics_sum['f1_score']:.4f}")

print("\n========== TEST FINISHED ==========")
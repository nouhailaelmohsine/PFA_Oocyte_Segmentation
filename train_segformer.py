"""
Lancement entraînement SegFormer
"""

import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils.dataset import OocyteDataset
from src.models.segformer import get_segformer
from src.training.trainer import Trainer

# ── Config ──────────────────────────────────────────────────────
TRAIN_IMAGES = "data/processed/train/images"
TRAIN_MASKS  = "data/processed/train/masks"
VAL_IMAGES   = "data/processed/val/images"
VAL_MASKS    = "data/processed/val/masks"

NUM_CLASSES  = 5
IMAGE_SIZE   = 512
BATCH_SIZE   = 4
EPOCHS       = 50
LR           = 6e-5  # ← plus petit pour SegFormer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device : {DEVICE}")

# ── Transformations ──────────────────────────────────────────────
train_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# ── Datasets ─────────────────────────────────────────────────────
train_dataset = OocyteDataset(TRAIN_IMAGES, TRAIN_MASKS, train_transform)
val_dataset   = OocyteDataset(VAL_IMAGES,   VAL_MASKS,   val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, drop_last=True)

print(f"Train : {len(train_dataset)} | Val : {len(val_dataset)}")

# ── Modèle ───────────────────────────────────────────────────────
model = get_segformer(num_classes=NUM_CLASSES)

# ── Trainer ──────────────────────────────────────────────────────
trainer = Trainer(
    model          = model,
    train_loader   = train_loader,
    val_loader     = val_loader,
    device         = DEVICE,
    num_classes    = NUM_CLASSES,
    learning_rate  = LR,
    checkpoint_dir = "outputs/checkpoints",
)

# ── Lancement ────────────────────────────────────────────────────
history = trainer.fit(epochs=EPOCHS, filename="best_segformer.pth")
print("✅ Entraînement SegFormer terminé !")
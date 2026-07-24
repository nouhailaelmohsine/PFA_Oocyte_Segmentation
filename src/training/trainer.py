"""
trainer.py
==========================

Trainer générique pour la segmentation multiclasses.


"""

from pathlib import Path

import torch
from tqdm import tqdm

from src.training.losses import CombinedLoss
from src.training.metrics import SegmentationMetrics

class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        num_classes,
        learning_rate=1e-4,
        checkpoint_dir="checkpoints",
    ):

        self.device = device

        self.model = model.to(device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.criterion = CombinedLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )

        self.metrics = SegmentationMetrics(num_classes)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.best_loss = float("inf")

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "dice": [],
            "iou": [],
            "pixel_accuracy": [],
            "precision": [],
            "recall": [],
            "f1_score": [],
        }

    def save_checkpoint(self, epoch, filename="best_model.pth"):

        path = self.checkpoint_dir / filename

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

        print(f"\nModel saved : {path}")

        # Sauvegarde sur Drive
        drive_path = "/content/drive/MyDrive/PFA_Oocyte/outputs/checkpoints/" + filename
        try:
            import shutil, os
            os.makedirs("/content/drive/MyDrive/PFA_Oocyte/outputs/checkpoints", exist_ok=True)
            shutil.copy(str(path), drive_path)
            print(f"Drive saved : {drive_path}")
        except Exception as e:
           print(f"[WARN] Drive save failed: {e}")

    def train_one_epoch(self):
       
        self.model.train()

        running_loss = 0.0

        progress_bar = tqdm(
            self.train_loader,
            desc="Training",
            leave=False
        )

        for images, masks in progress_bar:

            images = images.to(self.device)
            masks = masks.to(self.device)

            # Remise à zéro des gradients
            self.optimizer.zero_grad()

            # Forward
            outputs = self.model(images)

            # Calcul de la loss
            loss = self.criterion(outputs, masks)

            # Backpropagation
            loss.backward()

            # Mise à jour des poids
            self.optimizer.step()

            running_loss += loss.item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        epoch_loss = running_loss / len(self.train_loader)

        return epoch_loss


    @torch.no_grad()
    def validate(self):
        """
        Effectue une validation complète.
        """

        self.model.eval()

        running_loss = 0.0

        metrics_sum = {
            "pixel_accuracy": 0.0,
            "dice": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }

        progress_bar = tqdm(
            self.val_loader,
            desc="Validation",
            leave=False
        )

        for images, masks in progress_bar:

            images = images.to(self.device)
            masks = masks.to(self.device)

            outputs = self.model(images)

            loss = self.criterion(outputs, masks)

            running_loss += loss.item()

            results = self.metrics.compute_all(
                outputs,
                masks
            )

            for key in metrics_sum:
                metrics_sum[key] += results[key]

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{results['dice']:.4f}"
            )

        val_loss = running_loss / len(self.val_loader)

        for key in metrics_sum:
            metrics_sum[key] /= len(self.val_loader)

        return val_loss, metrics_sum

    def fit(self, epochs=50, filename="best_model.pth"):

        patience = 10
        patience_counter = 0

        print("\n========== TRAINING START ==========\n")

        for epoch in range(epochs):

            print(f"\nEpoch [{epoch+1}/{epochs}]")

            # -------------------------
            # Train
            # -------------------------

            train_loss = self.train_one_epoch()

            # -------------------------
            # Validation
            # -------------------------

            val_loss, metrics = self.validate()

            # -------------------------
            # Scheduler
            # -------------------------

            self.scheduler.step(val_loss)

            # -------------------------
            # Save history
            # -------------------------

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            self.history["dice"].append(metrics["dice"])
            self.history["iou"].append(metrics["iou"])
            self.history["pixel_accuracy"].append(metrics["pixel_accuracy"])
            self.history["precision"].append(metrics["precision"])
            self.history["recall"].append(metrics["recall"])
            self.history["f1_score"].append(metrics["f1_score"])

            # -------------------------
            # Print metrics
            # -------------------------

            print(f"Train Loss : {train_loss:.4f}")
            print(f"Val Loss   : {val_loss:.4f}")
            print(f"Dice       : {metrics['dice']:.4f}")
            print(f"IoU        : {metrics['iou']:.4f}")
            print(f"Accuracy   : {metrics['pixel_accuracy']:.4f}")
            print(f"Precision  : {metrics['precision']:.4f}")
            print(f"Recall     : {metrics['recall']:.4f}")
            print(f"F1 Score   : {metrics['f1_score']:.4f}")

            # -------------------------
            # Save best model
            # -------------------------

            if val_loss < self.best_loss:

                self.best_loss = val_loss

                self.save_checkpoint(epoch + 1, filename=filename)

                patience_counter = 0

                print("\nBest model updated.")

            else:

                patience_counter += 1

            # -------------------------
            # Early stopping
            # -------------------------

            if patience_counter >= patience:

                print("\nEarly stopping activated.")

                break

        print("\n========== TRAINING FINISHED ==========\n")

        return self.history

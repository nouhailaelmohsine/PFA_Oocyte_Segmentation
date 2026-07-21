"""
metrics.py
==========================

Métriques d'évaluation pour la segmentation multiclasses.

Métriques :
- Dice Score
- IoU (Intersection over Union)
- Pixel Accuracy
- Precision
- Recall
- F1 Score
"""

import torch
import torch.nn.functional as F


class SegmentationMetrics:
    """
    Calcul des métriques pour la segmentation multiclasses.
    """

    def __init__(self, num_classes):
        self.num_classes = num_classes

    def _get_predictions(self, logits):
        """
        Convertit les logits en classes prédites.

        Parameters
        ----------
        logits : Tensor
            Shape (B, C, H, W)

        Returns
        -------
        Tensor
            Shape (B, H, W)
        """
        return torch.argmax(logits, dim=1)

    def pixel_accuracy(self, logits, targets):
        """
        Pixel Accuracy
        """

        preds = self._get_predictions(logits)

        correct = (preds == targets).float().sum()

        total = targets.numel()

        return (correct / total).item()

    def dice_score(self, logits, targets, smooth=1e-6):
        """
        Dice Score moyen.
        """

        preds = self._get_predictions(logits)

        dices = []

        for cls in range(1, self.num_classes):

            pred = (preds == cls).float()

            target = (targets == cls).float()

            intersection = (pred * target).sum()

            union = pred.sum() + target.sum()

            dice = (2 * intersection + smooth) / (union + smooth)

            dices.append(dice)

        return torch.mean(torch.stack(dices)).item()

    def iou_score(self, logits, targets, smooth=1e-6):
        """
        Mean IoU
        """

        preds = self._get_predictions(logits)

        ious = []

        for cls in range(1, self.num_classes):

            pred = (preds == cls).float()

            target = (targets == cls).float()

            intersection = (pred * target).sum()

            union = pred.sum() + target.sum() - intersection

            iou = (intersection + smooth) / (union + smooth)

            ious.append(iou)

        return torch.mean(torch.stack(ious)).item()

    def precision(self, logits, targets, smooth=1e-6):
        """
        Precision moyenne.
        """

        preds = self._get_predictions(logits)

        precisions = []

        for cls in range(1, self.num_classes):

            pred = (preds == cls).float()

            target = (targets == cls).float()

            tp = (pred * target).sum()

            fp = (pred * (1 - target)).sum()

            precision = (tp + smooth) / (tp + fp + smooth)

            precisions.append(precision)

        return torch.mean(torch.stack(precisions)).item()

    def recall(self, logits, targets, smooth=1e-6):
        """
        Recall moyen.
        """

        preds = self._get_predictions(logits)

        recalls = []

        for cls in range(1, self.num_classes):

            pred = (preds == cls).float()

            target = (targets == cls).float()

            tp = (pred * target).sum()

            fn = ((1 - pred) * target).sum()

            recall = (tp + smooth) / (tp + fn + smooth)

            recalls.append(recall)

        return torch.mean(torch.stack(recalls)).item()

    def f1_score(self, logits, targets, smooth=1e-6):
        """
        F1 Score moyen.
        """

        precision = self.precision(logits, targets, smooth)

        recall = self.recall(logits, targets, smooth)

        f1 = (2 * precision * recall + smooth) / (
            precision + recall + smooth
        )

        return f1

    def compute_all(self, logits, targets):
        """
        Retourne toutes les métriques dans un dictionnaire.
        """

        return {
            "pixel_accuracy": self.pixel_accuracy(logits, targets),
            "dice": self.dice_score(logits, targets),
            "iou": self.iou_score(logits, targets),
            "precision": self.precision(logits, targets),
            "recall": self.recall(logits, targets),
            "f1_score": self.f1_score(logits, targets),
        }

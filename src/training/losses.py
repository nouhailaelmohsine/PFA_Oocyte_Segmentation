"""
losses.py
==========================

Fonctions de perte pour la segmentation multiclasses.

Utilise :
- CrossEntropy Loss
- Dice Loss
- Combined Loss (CrossEntropy + Dice)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss pour la segmentation multiclasses.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Parameters
        ----------
        logits : Tensor
            (B, C, H, W)

        targets : Tensor
            (B, H, W)
        """

        num_classes = logits.shape[1]

        # Probabilités
        probs = F.softmax(logits, dim=1)

        # One-hot des masques
        targets_one_hot = F.one_hot(
            targets,
            num_classes=num_classes
        )

        targets_one_hot = targets_one_hot.permute(
            0, 3, 1, 2
        ).float()

        intersection = (probs * targets_one_hot).sum(dim=(2, 3))

        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))

        dice = (2 * intersection + self.smooth) / (
          union + self.smooth
        )

        # Ignorer le background (classe 0)
        dice = dice[:, 1:]

        loss = 1 - dice.mean()

        return loss


class CombinedLoss(nn.Module):
    """
    CrossEntropy + Dice Loss
    """

    def __init__(self,
                 ce_weight=1.0,
                 dice_weight=1.0):

        super().__init__()

        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        ce_loss = self.ce(logits, targets)

        dice_loss = self.dice(logits, targets)

        total_loss = (
            self.ce_weight * ce_loss
            +
            self.dice_weight * dice_loss
        )

        return total_loss
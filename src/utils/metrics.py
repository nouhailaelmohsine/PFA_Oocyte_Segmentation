"""
utils/metrics.py
=========================================================
Evaluation metrics for multiclass segmentation.

Classes:
0 : Background
1 : OOP
2 : PVS
3 : ZP
4 : PBI
"""

import numpy as np


class SegmentationMetrics:

    def __init__(self, num_classes=5, smooth=1e-6):

        self.num_classes = num_classes
        self.smooth = smooth

    def compute(self, gt, pred):

        dices = []
        ious = []
        precisions = []
        recalls = []

        correct = np.sum(gt == pred)
        total = gt.size

        pixel_accuracy = correct / total

        for cls in range(1, self.num_classes):

            gt_cls = (gt == cls).astype(np.uint8)
            pred_cls = (pred == cls).astype(np.uint8)

            tp = np.sum(gt_cls * pred_cls)

            fp = np.sum((gt_cls == 0) & (pred_cls == 1))

            fn = np.sum((gt_cls == 1) & (pred_cls == 0))

            union = np.sum(gt_cls) + np.sum(pred_cls)

            dice = (
                2 * tp + self.smooth
            ) / (
                union + self.smooth
            )

            iou = (
                tp + self.smooth
            ) / (
                union - tp + self.smooth
            )

            precision = (
                tp + self.smooth
            ) / (
                tp + fp + self.smooth
            )

            recall = (
                tp + self.smooth
            ) / (
                tp + fn + self.smooth
            )

            dices.append(dice)
            ious.append(iou)
            precisions.append(precision)
            recalls.append(recall)

        dice = np.mean(dices)
        iou = np.mean(ious)
        precision = np.mean(precisions)
        recall = np.mean(recalls)

        f1 = (
            2 * precision * recall
        ) / (
            precision + recall + self.smooth
        )

        return {
            "Pixel Accuracy": pixel_accuracy,
            "Dice": dice,
            "IoU": iou,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }






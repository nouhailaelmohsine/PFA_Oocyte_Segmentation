"""
evaluate.py
===========
Évaluation complète sur le set de test.
Compare DeepLabV3 et SegFormer sur les 173 images de test.

Usage :
    python evaluate.py --model_type deeplabv3 --model outputs/checkpoints/best_deeplabv3plus.pth
    python evaluate.py --model_type segformer  --model outputs/checkpoints/best_segformer.pth
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils.dataset import OocyteDataset

# ── Métriques ─────────────────────────────────────────────────────
def compute_metrics(pred, mask, num_classes=5):
    dice_scores = []
    iou_scores  = []
    prec_scores = []
    rec_scores  = []

    for c in range(1, num_classes):  # ignore fond
        pred_c = (pred == c).astype(float)
        mask_c = (mask == c).astype(float)

        TP = (pred_c * mask_c).sum()
        FP = (pred_c * (1 - mask_c)).sum()
        FN = ((1 - pred_c) * mask_c).sum()

        union_dice = pred_c.sum() + mask_c.sum()
        union_iou  = TP + FP + FN

        if union_dice == 0:
            dice_scores.append(1.0)
            iou_scores.append(1.0)
            prec_scores.append(1.0)
            rec_scores.append(1.0)
        else:
            dice_scores.append(float(2 * TP / union_dice))
            iou_scores.append(float(TP / union_iou) if union_iou > 0 else 1.0)
            prec_scores.append(float(TP / (TP + FP)) if (TP + FP) > 0 else 1.0)
            rec_scores.append(float(TP / (TP + FN)) if (TP + FN) > 0 else 1.0)

    return {
        "dice"      : np.mean(dice_scores),
        "iou"       : np.mean(iou_scores),
        "precision" : np.mean(prec_scores),
        "recall"    : np.mean(rec_scores),
    }

# ── Évaluation ────────────────────────────────────────────────────
def evaluate(model, test_loader, device, num_classes=5):
    model.eval()

    all_metrics = {
        "dice"      : [],
        "iou"       : [],
        "precision" : [],
        "recall"    : [],
        "accuracy"  : [],
    }

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Évaluation"):
            images = images.to(device)
            masks  = masks.to(device)

            outputs = model(images)
            preds   = outputs.argmax(dim=1)

            for pred, mask in zip(preds, masks):
                pred = pred.cpu().numpy()
                mask = mask.cpu().numpy()

                # Métriques par classe
                m = compute_metrics(pred, mask, num_classes)
                all_metrics["dice"].append(m["dice"])
                all_metrics["iou"].append(m["iou"])
                all_metrics["precision"].append(m["precision"])
                all_metrics["recall"].append(m["recall"])

                # Accuracy pixel
                accuracy = float((pred == mask).sum() / mask.size)
                all_metrics["accuracy"].append(accuracy)

    # Moyennes finales
    results = {k: round(float(np.mean(v)), 4) for k, v in all_metrics.items()}
    f1 = 2 * results["precision"] * results["recall"] / (results["precision"] + results["recall"] + 1e-8)
    results["f1_score"] = round(f1, 4)

    return results

# ── Main ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation sur test set")
    parser.add_argument("--model",      required=True, help="Chemin vers le modèle .pth")
    parser.add_argument("--model_type", required=True, choices=["deeplabv3", "segformer"])
    parser.add_argument("--test_images", default="data/processed/test/images")
    parser.add_argument("--test_masks",  default="data/processed/test/masks")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    # ── Charger modèle ──
    if args.model_type == "segformer":
        from src.models.segformer import get_segformer
        model = get_segformer(num_classes=args.num_classes)
    else:
        from src.models.deeplabv3plus import get_deeplabv3plus
        model = get_deeplabv3plus(num_classes=args.num_classes)

    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    print(f"✅ Modèle chargé : {args.model}")

    # ── Dataset test ──
    test_transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std =(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    test_dataset = OocyteDataset(
        args.test_images,
        args.test_masks,
        test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )

    print(f"Test set : {len(test_dataset)} images\n")

    # ── Évaluation ──
    results = evaluate(model, test_loader, device, args.num_classes)

    # ── Résultats ──
    print("\n" + "="*45)
    print(f"  RÉSULTATS — {args.model_type.upper()} sur Test Set")
    print("="*45)
    print(f"  Dice Score : {results['dice']:.4f}  ({results['dice']*100:.2f}%)")
    print(f"  IoU        : {results['iou']:.4f}  ({results['iou']*100:.2f}%)")
    print(f"  Accuracy   : {results['accuracy']:.4f}  ({results['accuracy']*100:.2f}%)")
    print(f"  Precision  : {results['precision']:.4f}  ({results['precision']*100:.2f}%)")
    print(f"  Recall     : {results['recall']:.4f}  ({results['recall']*100:.2f}%)")
    print(f"  F1 Score   : {results['f1_score']:.4f}  ({results['f1_score']*100:.2f}%)")
    print("="*45)

    # ── Sauvegarde résultats ──
    import json
    out_path = Path(f"outputs/results_{args.model_type}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"model": args.model_type, "results": results}, f, indent=2)
    print(f"\n✅ Résultats sauvegardés : {out_path}")
"""
inference.py
=========================================================
Chargement du modèle UNet++ (meilleur modèle retenu après
comparaison) et prédiction sur une image unique fournie par
l'utilisateur (upload dans l'application).
"""

import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models.unetplusplus import UNetPlusPlus

CHECKPOINT_PATH = "checkpoints/best_unetpp.pth"
NUM_CLASSES = 5
IMAGE_SIZE = 512

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])


def load_model(checkpoint_path=CHECKPOINT_PATH, device=None):
    """
    Charge le modèle UNet++ à partir du meilleur checkpoint.
    À appeler une seule fois (mettre en cache côté Streamlit
    avec @st.cache_resource).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNetPlusPlus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, device


def predict(image_rgb, model, device):
    """
    Prédit le masque de segmentation pour une image RGB (numpy array,
    telle qu'uploadée par l'utilisateur, valeurs 0-255).

    Parameters
    ----------
    image_rgb : np.ndarray (H, W, 3), uint8
    model, device : retournés par load_model()

    Returns
    -------
    mask_pred : np.ndarray (512, 512), valeurs 0-4
    image_resized : np.ndarray (512, 512, 3), l'image redimensionnée
                    correspondant exactement au masque (utile pour
                    l'affichage et le rapport)
    """
    transformed = _transform(image=image_rgb)
    tensor = transformed["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        mask_pred = output.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)

    # Image redimensionnée (sans normalisation) pour l'affichage
    image_resized = A.Resize(IMAGE_SIZE, IMAGE_SIZE)(image=image_rgb)["image"]

    return mask_pred, image_resized
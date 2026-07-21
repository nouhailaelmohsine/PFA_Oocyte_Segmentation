"""
dataloader.py
==========================


"""

from pathlib import Path

from torch.utils.data import DataLoader

from utils.dataset import OocyteDataset
from preprocessing.augmentation import (
    get_train_transform,
    get_val_transform,
    get_test_transform,
)


def create_dataloaders(
    data_dir,
    batch_size=8,
    num_workers=2,
    pin_memory=True,
):
    """
    Crée les DataLoaders.

    Parameters
    ----------
    data_dir : str or Path
        Dossier contenant :
            train/
            val/
            test/

    batch_size : int
        Taille du batch.

    num_workers : int
        Nombre de workers.

    pin_memory : bool
        Accélère le transfert CPU -> GPU.

    Returns
    -------
    train_loader
    val_loader
    test_loader
    """

    # Conversion en Path
    data_dir = Path(data_dir)

    # ==========================
    # Train Dataset
    # ==========================

    train_dataset = OocyteDataset(
        image_dir=data_dir / "train" / "images",
        mask_dir=data_dir / "train" / "masks",
        transform=get_train_transform(),
    )

    # ==========================
    # Validation Dataset
    # ==========================

    val_dataset = OocyteDataset(
        image_dir=data_dir / "val" / "images",
        mask_dir=data_dir / "val" / "masks",
        transform=get_val_transform(),
    )

    # ==========================
    # Test Dataset
    # ==========================

    test_dataset = OocyteDataset(
        image_dir=data_dir / "test" / "images",
        mask_dir=data_dir / "test" / "masks",
        transform=get_test_transform(),
    )

    # ==========================
    # DataLoaders
    # ==========================

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir="data/processed",
        batch_size=8,
        num_workers=2,
    )

    print(f"Train batches : {len(train_loader)}")
    print(f"Validation batches : {len(val_loader)}")
    print(f"Test batches : {len(test_loader)}")
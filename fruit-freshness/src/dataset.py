"""
Data loading and augmentation.

Expected folder layout (ImageFolder style):

    data/train/ripe/*.jpg
    data/train/unripe/*.jpg
    data/train/rotten/*.jpg
    data/val/ripe/*.jpg
    data/val/unripe/*.jpg
    data/val/rotten/*.jpg

You can mix apple and orange photos freely inside each class folder --
this model classifies ripeness state only, not fruit type. If you'd
rather also distinguish fruit type, rename folders to e.g.
apple_ripe / orange_ripe / ... and update CLASS_NAMES in config.py.
"""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import IMG_SIZE, MEAN, STD, TRAIN_DIR, VAL_DIR, BATCH_SIZE


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    return train_tf, val_tf


def get_dataloaders(batch_size: int = BATCH_SIZE, num_workers: int = 2):
    train_tf, val_tf = build_transforms()

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tf)

    # Sanity check: folder-derived classes must match config.CLASS_NAMES order.
    from config import CLASS_NAMES
    assert train_ds.classes == CLASS_NAMES, (
        f"Class mismatch! ImageFolder found {train_ds.classes} but "
        f"config.CLASS_NAMES is {CLASS_NAMES}. Fix folder names or config."
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, train_ds.classes

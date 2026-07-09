"""
Train EfficientNet-B0 on the ripe / rotten / unripe dataset.

Two-stage fine-tuning:
  Stage 1 - freeze the pretrained backbone, train only the new
            classifier head for a few epochs (fast, stabilizes the head).
  Stage 2 - unfreeze the whole network and fine-tune end-to-end at a
            lower learning rate.

Usage:
    cd src
    python train.py --epochs-head 5 --epochs-finetune 15

Requires data/train/<class>/*.jpg and data/val/<class>/*.jpg to exist
(see dataset.py docstring for layout).
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import (
    CLASS_NAMES, MODELS_DIR, PYTORCH_CKPT, LABELS_PATH,
    LR_HEAD, LR_FINE_TUNE, WEIGHT_DECAY, EPOCHS_HEAD, EPOCHS_FINE_TUNE,
    BATCH_SIZE,
)
from dataset import get_dataloaders
from model import build_model, freeze_backbone, unfreeze_all


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    torch.set_grad_enabled(train)
    for images, labels in tqdm(loader, desc="train" if train else "val", leave=False):
        images, labels = images.to(device), labels.to(device)

        if train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs-finetune", type=int, default=EPOCHS_FINE_TUNE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(MODELS_DIR, exist_ok=True)

    train_loader, val_loader, classes = get_dataloaders(batch_size=args.batch_size)
    print(f"Classes (label order): {classes}")
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    model = build_model(num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    # ---------------- Stage 1: train head only ----------------
    print("\n=== Stage 1: training classifier head (backbone frozen) ===")
    freeze_backbone(model)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR_HEAD, weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs_head, 1))

    for epoch in range(args.epochs_head):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        print(f"[head {epoch+1}/{args.epochs_head}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"({time.time()-t0:.1f}s)")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), PYTORCH_CKPT)

    # ---------------- Stage 2: fine-tune full network ----------------
    print("\n=== Stage 2: fine-tuning full network ===")
    unfreeze_all(model)
    optimizer = AdamW(model.parameters(), lr=LR_FINE_TUNE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs_finetune, 1))

    for epoch in range(args.epochs_finetune):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        print(f"[finetune {epoch+1}/{args.epochs_finetune}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"({time.time()-t0:.1f}s)")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), PYTORCH_CKPT)
            print(f"  -> new best model saved (val_acc={val_acc:.4f})")

    with open(LABELS_PATH, "w") as f:
        json.dump(classes, f)

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint saved to: {PYTORCH_CKPT}")
    print(f"Labels saved to: {LABELS_PATH}")
    print("\nNext step: python export_onnx.py")


if __name__ == "__main__":
    main()

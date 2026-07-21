"""
train.py
--------
Run: python train.py --csv metadata.csv --images ./images --epochs 15

Phase 1: freeze backbone, train head only (few epochs, fast).
Phase 2: unfreeze, fine-tune whole network at low LR.
"""

import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import PlantOrganDataset
from model import build_model, get_transforms


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for images, labels, _organ in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_finetune", type=float, default=1e-4)
    ap.add_argument("--freeze_epochs", type=int, default=3)
    ap.add_argument("--out", default="checkpoint.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] device={device}")

    train_ds = PlantOrganDataset(args.csv, args.images, "train", get_transforms(train=True))
    val_ds = PlantOrganDataset(args.csv, args.images, "val", get_transforms(train=False),
                                label_map=train_ds.label_map)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    num_classes = train_ds.num_classes
    print(f"[TRAIN] num_classes={num_classes} train={len(train_ds)} val={len(val_ds)}")

    model = build_model(num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0

    # Phase 1: head only
    model.freeze_backbone()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_head
    )
    for epoch in range(args.freeze_epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        print(f"[HEAD {epoch+1}/{args.freeze_epochs}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            _save(model, train_ds, args.out)

    # Phase 2: fine-tune everything
    model.unfreeze_backbone()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_finetune)
    remaining = args.epochs - args.freeze_epochs
    for epoch in range(remaining):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        print(f"[FT {epoch+1}/{remaining}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            _save(model, train_ds, args.out)

    print(f"[TRAIN] done. best_val_acc={best_acc:.4f} saved to {args.out}")


def _save(model, train_ds, path):
    torch.save({
        "model_state": model.state_dict(),
        "label_map": train_ds.label_map,
        "species_names": train_ds.species_names,
    }, path)
    with open(path + ".labels.json", "w") as f:
        json.dump({
            "label_map": train_ds.label_map,
            "species_names": train_ds.species_names,
        }, f, indent=2)


if __name__ == "__main__":
    main()
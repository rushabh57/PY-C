"""
train_baseline_gap.py
-----------------------
Trains a linear-probe baseline for Table 3's "CNN with GAP [2]" row:
frozen ImageNet-pretrained EfficientNet-B0 + Global Average Pooling +
a single linear classifier head, trained on YOUR leaf images.

Honesty note: this is a same-dataset ablation, not a reproduction of
Azadnia et al.'s actual paper (which trains on a much larger corpus).
It answers a narrower, legitimate question: on this exact tiny dataset,
does a lightweight supervised CNN beat the frozen DINOv2 + prototype
approach? Label it that way wherever these numbers are used.

Run:
  python train_baseline_gap.py --csv metadata.csv --root ./ds/tiny_dataset --organ leaf --epochs 30 --out baseline_gap.pt
"""

import argparse
import time

import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os


class LeafDataset(Dataset):
    def __init__(self, df, root, species_to_idx, transform):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.species_to_idx = species_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, row["filename"])).convert("RGB")
        return self.transform(img), self.species_to_idx[row["species_id"]]


def get_transform(train):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])


class GAPClassifier(nn.Module):
    """EfficientNet-B0 backbone (frozen) + GAP (built into EfficientNet's
    own avgpool) + a single trainable linear head -- the architecture
    Azadnia et al. [2] describe."""

    def __init__(self, num_classes):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.gap = backbone.avgpool  # global average pooling
        in_features = backbone.classifier[1].in_features
        self.head = nn.Linear(in_features, num_classes)
        for p in self.features.parameters():
            p.requires_grad = False  # frozen backbone -- only the head trains

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--organ", default="leaf")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="baseline_gap.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.csv)
    df = df[df["organ"] == args.organ]

    species_ids = sorted(df["species_id"].unique())
    species_to_idx = {sid: i for i, sid in enumerate(species_ids)}
    idx_to_species = {i: sid for sid, i in species_to_idx.items()}

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    print(f"[BASELINE-GAP] organ={args.organ}  train={len(train_df)}  val={len(val_df)}  classes={len(species_ids)}")

    train_ds = LeafDataset(train_df, args.root, species_to_idx, get_transform(train=True))
    val_ds = LeafDataset(val_df, args.root, species_to_idx, get_transform(train=False))
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    model = GAPClassifier(len(species_ids)).to(device)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total if total else 0.0
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "species_to_idx": species_to_idx,
                        "idx_to_species": idx_to_species}, args.out)
        if (epoch + 1) % 5 == 0:
            print(f"[BASELINE-GAP] epoch {epoch+1}/{args.epochs}  val_acc={val_acc:.4f}  best={best_acc:.4f}")

    print(f"[BASELINE-GAP] done. best_val_acc={best_acc:.4f}, saved to {args.out}")


if __name__ == "__main__":
    main()
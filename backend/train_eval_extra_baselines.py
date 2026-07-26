"""
train_eval_extra_baselines.py
-------------------------------
Fills Table 3's "Benchmarked CNN [3]" and "Lightweight fusion CNN [4]" rows
(Leaf input).

IMPORTANT HONESTY NOTE -- read before using these numbers in a paper:
  The exact papers behind citations [3] and [4] were not identified in this
  project. Rather than guess at architectures that might not match what [3]
  and [4] actually describe, this script uses two clearly-labeled GENERIC
  standard architectures, following the same frozen-backbone + linear-head
  pattern as your existing CNN-with-GAP [2] baseline:

    Benchmarked CNN [3]        -> ResNet18, ImageNet-pretrained, frozen
                                   backbone + GAP + linear head. A common,
                                   general-purpose "benchmark CNN" choice.
    Lightweight fusion CNN [4] -> MobileNetV2, ImageNet-pretrained, frozen
                                   backbone + GAP + linear head. Chosen for
                                   its low parameter count ("lightweight"),
                                   NOT because it implements any specific
                                   fusion mechanism -- no multi-organ fusion
                                   is tested here, only leaf, matching the
                                   "Leaf" row in your table.

  Before submitting: if [3] and [4] turn out to refer to specific published
  architectures, replace the backbones below and re-run. Until then, label
  these rows in your paper as "same-data ablation, standard architecture"
  exactly like your CNN with GAP [2] row already does.

Run:
  python train_eval_extra_baselines.py --csv metadata.csv --root ./ds/tiny_dataset --organ leaf --epochs 30
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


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


class ResNet18Classifier(nn.Module):
    """Frozen ImageNet ResNet18 + GAP (built-in) + trainable linear head.
    Stands in for 'Benchmarked CNN [3]' -- a generic standard-CNN benchmark."""

    def __init__(self, num_classes):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # everything up to GAP
        in_features = backbone.fc.in_features
        self.head = nn.Linear(in_features, num_classes)
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.head(x)


class MobileNetV2Classifier(nn.Module):
    """Frozen ImageNet MobileNetV2 + GAP + trainable linear head. Stands in for
    'Lightweight fusion CNN [4]' -- chosen for low param count, NOT because it
    implements fusion (no multi-organ fusion is tested in this script)."""

    def __init__(self, num_classes):
        super().__init__()
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.gap = nn.AdaptiveAvgPool2d(1)
        in_features = backbone.last_channel
        self.head = nn.Linear(in_features, num_classes)
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def train_and_eval(model_cls, model_label, train_df, val_df, root, species_to_idx,
                    idx_to_species, num_classes, device, epochs, lr):
    train_ds = LeafDataset(train_df, root, species_to_idx, get_transform(train=True))
    val_ds = LeafDataset(val_df, root, species_to_idx, get_transform(train=False))
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    model = model_cls(num_classes).to(device)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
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
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"[{model_label}] epoch {epoch+1}/{epochs}  val_acc={val_acc:.4f}  best={best_acc:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    # Full evaluation on best checkpoint: Top-1, Macro-F1, AUC, params, latency
    y_true, y_pred, prob_matrix, latencies_ms = [], [], [], []
    for _, row in val_df.iterrows():
        img = Image.open(os.path.join(root, row["filename"])).convert("RGB")
        x = get_transform(train=False)(img).unsqueeze(0).to(device)
        t0 = time.time()
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latencies_ms.append((time.time() - t0) * 1000)
        pred_idx = int(probs.argmax())
        y_true.append(row["species_id"])
        y_pred.append(idx_to_species[pred_idx])
        prob_matrix.append(probs)

    top1_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    try:
        y_true_idx = [species_to_idx[t] for t in y_true]
        macro_auc = roc_auc_score(y_true_idx, np.array(prob_matrix), multi_class="ovr", average="macro")
    except ValueError as e:
        macro_auc = float("nan")
        print(f"[{model_label}][WARN] AUC not computable: {e}")

    n_params_full = sum(p.numel() for p in model.parameters()) / 1e6
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    mean_latency_ms = sum(latencies_ms) / len(latencies_ms)

    print(f"\n[{model_label}] Top-1 accuracy : {top1_acc:.4f}")
    print(f"[{model_label}] Macro-F1       : {macro_f1:.4f}")
    print(f"[{model_label}] Macro AUC (OvR): {macro_auc:.4f}")
    print(f"[{model_label}] Params (M)     : {n_params_full:.1f}  ({n_params_trainable:.3f}M trainable)")
    print(f"[{model_label}] Latency (ms)   : {mean_latency_ms:.0f}")
    print(f"\n[{model_label}] Per-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "top1_pct": top1_acc * 100,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "params_m": n_params_full,
        "latency_ms": mean_latency_ms,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--organ", default="leaf")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.csv)
    df = df[df["organ"] == args.organ]

    species_ids = sorted(df["species_id"].unique())
    species_to_idx = {sid: i for i, sid in enumerate(species_ids)}
    idx_to_species = {i: sid for sid, i in species_to_idx.items()}

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    print(f"[EXTRA-BASELINES] organ={args.organ}  train={len(train_df)}  val={len(val_df)}  "
          f"classes={len(species_ids)}")

    print("\n=== Benchmarked CNN [3] (ResNet18, generic standard-CNN benchmark) ===")
    r3 = train_and_eval(ResNet18Classifier, "Benchmarked CNN [3]", train_df, val_df, args.root,
                         species_to_idx, idx_to_species, len(species_ids), device, args.epochs, args.lr)

    print("\n=== Lightweight fusion CNN [4] (MobileNetV2, generic lightweight benchmark) ===")
    r4 = train_and_eval(MobileNetV2Classifier, "Lightweight fusion CNN [4]", train_df, val_df, args.root,
                         species_to_idx, idx_to_species, len(species_ids), device, args.epochs, args.lr)

    print("\n[TABLE ROWS] Copy into Table 3:")
    print(f"| Benchmarked CNN [3] (same-data ablation, ResNet18) | {args.organ} | "
          f"{r3['top1_pct']:.1f} | {r3['macro_f1']:.3f} | {r3['macro_auc']:.3f} | "
          f"{r3['params_m']:.1f} | {r3['latency_ms']:.0f} |")
    print(f"| Lightweight fusion CNN [4] (same-data ablation, MobileNetV2) | {args.organ} | "
          f"{r4['top1_pct']:.1f} | {r4['macro_f1']:.3f} | {r4['macro_auc']:.3f} | "
          f"{r4['params_m']:.1f} | {r4['latency_ms']:.0f} |")

    print("\n[REQUIRED CAVEAT] These are generic standard-architecture stand-ins, not "
          "reproductions of whatever specific papers [3] and [4] cite. Confirm the actual "
          "cited architectures before final submission, or relabel these rows clearly as "
          "'ResNet18 baseline' / 'MobileNetV2 baseline' instead of using the [3]/[4] citation "
          "numbers, to avoid misrepresenting someone else's published work.")


if __name__ == "__main__":
    main()

# run this for benchmark and lightweight fusion CNN baselines (Leaf organ only):
# python train_eval_extra_baselines.py --csv metadata.csv --root .\ds\tiny_dataset --organ leaf --epochs 30
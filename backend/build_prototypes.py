"""
build_prototypes.py
--------------------
Builds per-species (and per-species+organ) prototype embeddings from your
dataset using a frozen DINOv2 backbone. No training loop -- this is
few-shot / metric-learning classification, so all you do is average
embeddings per class.

If --scan is passed, metadata.csv is regenerated directly from the
species/organ/image.jpg folder tree at --images, so it can never drift
from what's actually on disk.

Run:
  python build_prototypes.py --csv metadata.csv --images ./ds/tiny_dataset \
      --split train --augment 4 --out prototypes.pt --scan
"""

import argparse
import json
import os
import random
from collections import defaultdict

import pandas as pd
import torch
from PIL import Image

from model import build_embedding_backbone, get_transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def rebuild_metadata_from_disk(images_dir, csv_path, val_frac=0.2, seed=42):
    """Regenerate metadata.csv straight from the species/organ/image.jpg tree
    so it can never disagree with what's actually on disk."""
    random.seed(seed)
    rows = []

    species_dirs = sorted(
        d for d in os.listdir(images_dir)
        if os.path.isdir(os.path.join(images_dir, d))
    )
    print(f"[SCAN] found {len(species_dirs)} species folders under {images_dir}")

    for species_name in species_dirs:
        species_path = os.path.join(images_dir, species_name)
        organ_dirs = sorted(
            d for d in os.listdir(species_path)
            if os.path.isdir(os.path.join(species_path, d))
        )
        if not organ_dirs:
            print(f"[SCAN][WARN] {species_name}: no organ subfolders, skipping")
            continue

        species_rows = []
        for organ in organ_dirs:
            organ_path = os.path.join(species_path, organ)
            files = sorted(
                f for f in os.listdir(organ_path)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            )
            for fname in files:
                species_rows.append({
                    "filename": os.path.join(species_name, organ, fname),
                    "species_id": species_name,
                    "species_name": species_name.replace("_", " ").title(),
                    "organ": organ,
                })

        if not species_rows:
            print(f"[SCAN][WARN] {species_name}: organ folders exist but contain no images, skipping")
            continue

        random.shuffle(species_rows)
        n_val = max(1, int(len(species_rows) * val_frac)) if len(species_rows) > 1 else 0
        for i, row in enumerate(species_rows):
            row["split"] = "val" if i < n_val else "train"
        rows.extend(species_rows)

        print(f"[SCAN] {species_name}: {len(species_rows)} images across organs {organ_dirs} "
              f"({n_val} val / {len(species_rows) - n_val} train)")

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"[SCAN] wrote {len(df)} rows to {csv_path}")
    return df


def preflight_check(df, images_dir):
    """Catch every missing file in one pass instead of crashing mid-embedding."""
    missing = []
    for _, row in df.iterrows():
        full_path = os.path.join(images_dir, row["filename"])
        if not os.path.isfile(full_path):
            missing.append(full_path)
    if missing:
        print(f"[PROTO][WARN] {len(missing)} file(s) referenced in CSV are missing on disk:")
        for m in missing[:20]:
            print(f"  - {m}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--augment", type=int, default=1,
                     help="augmented views averaged per image (1 = no augmentation)")
    ap.add_argument("--out", default="prototypes.pt")
    ap.add_argument("--scan", action="store_true",
                     help="regenerate --csv directly from the folder tree at --images before running")
    ap.add_argument("--val_frac", type=float, default=0.2, help="only used with --scan")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PROTO] device={device}")

    if args.scan:
        df_full = rebuild_metadata_from_disk(args.images, args.csv, args.val_frac)
    else:
        df_full = pd.read_csv(args.csv)

    df = df_full[df_full["split"] == args.split].reset_index(drop=True)
    print(f"[PROTO] {len(df)} images in split={args.split}")

    missing = preflight_check(df, args.images)
    if missing:
        df = df[~df["filename"].apply(lambda f: os.path.join(args.images, f) in missing)].reset_index(drop=True)
        print(f"[PROTO] continuing with {len(df)} valid rows after dropping missing files")

    backbone = build_embedding_backbone(device)
    eval_tf = get_transforms(train=False)
    aug_tf = get_transforms(train=True)

    sums = defaultdict(lambda: torch.zeros(backbone.embed_dim))
    counts = defaultdict(int)
    species_names = {}

    for i, row in df.iterrows():
        img_path = os.path.join(args.images, row["filename"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            print(f"[PROTO][WARN] skipping row {i} ({img_path}): {e}")
            continue

        species_id = row["species_id"]
        organ = row["organ"]
        species_names[species_id] = row["species_name"]

        views = [eval_tf(image)] if args.augment <= 1 else \
            [eval_tf(image)] + [aug_tf(image) for _ in range(args.augment - 1)]
        batch = torch.stack(views)
        embs = backbone.embed(batch).cpu()
        mean_emb = embs.mean(dim=0)

        sums[(species_id, organ)] += mean_emb
        counts[(species_id, organ)] += 1
        sums[(species_id, "all")] += mean_emb
        counts[(species_id, "all")] += 1

        if (i + 1) % 25 == 0:
            print(f"[PROTO] {i + 1}/{len(df)} embedded")

    prototypes = {
        key: torch.nn.functional.normalize(total / counts[key], dim=0)
        for key, total in sums.items()
        if counts[key] > 0
    }

    all_species = set(df_full["species_id"])
    covered_species = {sid for sid, organ in prototypes if organ == "all"}
    skipped = all_species - covered_species
    if skipped:
        print(f"[PROTO][WARN] no usable train-split images for species: {skipped}")

    torch.save({
        "prototypes": prototypes,
        "species_names": species_names,
        "embed_dim": backbone.embed_dim,
    }, args.out)

    with open(args.out + ".labels.json", "w") as f:
        json.dump({"species_names": species_names}, f, indent=2)

    print(f"[PROTO] saved {len(prototypes)} prototype vectors to {args.out}")


if __name__ == "__main__":
    main()
"""
build_metadata.py
------------------
Turns a small, self-collected dataset into metadata.csv (same format
train.py / dataset.py already expect). No huge external download needed.

Expected folder structure (you create this yourself):

  tiny_dataset/
    mango/
      leaf/
        img1.jpg
        img2.jpg
      flower/
        img1.jpg
    neem/
      leaf/
        img1.jpg
    hibiscus/
      leaf/
        img1.jpg
      flower/
        img1.jpg
        img2.jpg

  - Top-level folder name = species (used as both species_id and species_name)
  - Second-level folder name = organ (leaf / flower / fruit / bark) — any
    images with an organ folder name not in that list still work, just
    won't align with ORGAN_RELIABILITY weights in infer_utils.py
  - At least ~15-20 images per species is enough for a small proof-of-concept
    train/val split. More is better, but this is meant to stay lightweight.

Run:
  python build_metadata.py --root ./tiny_dataset --out metadata.csv --val_split 0.2
"""

import argparse
import os
import random
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to your tiny_dataset folder")
    ap.add_argument("--out", default="metadata.csv")
    ap.add_argument("--val_split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    valid_ext = {".jpg", ".jpeg", ".png", ".webp"}

    rows = []
    species_list = sorted(
        d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d))
    )

    if not species_list:
        raise SystemExit(f"No species folders found under {args.root}")

    for species in species_list:
        species_dir = os.path.join(args.root, species)
        organ_dirs = [d for d in os.listdir(species_dir) if os.path.isdir(os.path.join(species_dir, d))]

        if not organ_dirs:
            print(f"[WARN] {species}: no organ subfolders found, skipping")
            continue

        for organ in organ_dirs:
            organ_dir = os.path.join(species_dir, organ)
            files = [f for f in os.listdir(organ_dir) if os.path.splitext(f)[1].lower() in valid_ext]

            if not files:
                continue

            random.shuffle(files)
            n_val = max(1, int(len(files) * args.val_split)) if len(files) > 4 else 0

            for i, fname in enumerate(files):
                split = "val" if i < n_val else "train"
                rows.append({
                    "filename": os.path.join(species, organ, fname),
                    "species_id": species,
                    "species_name": species.replace("_", " ").title(),
                    "organ": organ.lower(),
                    "split": split,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images found. Check folder structure.")

    df.to_csv(args.out, index=False)
    print(f"[OK] wrote {len(df)} rows across {df['species_id'].nunique()} species to {args.out}")
    print(df.groupby(["species_id", "organ"]).size())
    print("\nSplit counts:")
    print(df["split"].value_counts())


if __name__ == "__main__":
    main()
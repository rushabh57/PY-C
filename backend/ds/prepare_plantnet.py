"""
prepare_plantnet.py
--------------------
One-time script to turn a downloaded PlantNet-300K dataset into the
metadata.csv format dataset.py expects.

PlantNet-300K ships as:
  images/<split>/<class_id>/<image_id>.jpg
  plantnet300K_metadata.json   -> per-image: {"organ": ..., "species": ..., "author": ...}
  plantnet300K_species_id_2_name.json -> class_id -> readable species name

Run:
  python prepare_plantnet.py --root ./plantnet_300K --out metadata.csv
"""

import argparse
import json
import os
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to extracted PlantNet-300K folder")
    ap.add_argument("--out", default="metadata.csv")
    args = ap.parse_args()

    with open(os.path.join(args.root, "plantnet300K_metadata.json")) as f:
        img_meta = json.load(f)
    with open(os.path.join(args.root, "plantnet300K_species_id_2_name.json")) as f:
        species_names = json.load(f)

    rows = []
    for split in ("train", "val", "test"):
        split_dir = os.path.join(args.root, "images", split)
        if not os.path.isdir(split_dir):
            continue
        for class_id in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_id)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                image_id = os.path.splitext(fname)[0]
                meta = img_meta.get(image_id, {})
                organ = meta.get("organ", "leaf")
                rows.append({
                    "filename": os.path.join("images", split, class_id, fname),
                    "species_id": class_id,
                    "species_name": species_names.get(class_id, class_id),
                    "organ": organ,
                    "split": split,
                })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"[PREP] wrote {len(df)} rows to {args.out}")
    print(df["organ"].value_counts())


if __name__ == "__main__":
    main()
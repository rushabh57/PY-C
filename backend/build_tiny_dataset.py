# #!/usr/bin/env python3
# """
# build_tiny_dataset.py  (iNaturalist edition)

# Collects openly-licensed leaf/flower images for a small set of plant species
# from iNaturalist, resizes them, and organizes them into:

#     tiny_dataset/
#       <species>/
#         leaf/001.jpg ...
#         flower/001.jpg ...

# Only photos with a permissive license (CC0, PD, CC-BY, CC-BY-SA, CC-BY-NC,
# CC-BY-NC-SA) are kept. An attributions.csv is written per species so you
# can properly cite each image in a paper.

# Organ split heuristic: iNaturalist observations can carry a "Plant
# Phenology" annotation (Flowering / No evidence of flowering). We use
# Flowering-annotated observations for flower/ and non-flowering ones for
# leaf/. It's an approximation, not perfect -- spot-check the results.

# Usage:
#     pip install requests pillow
#     python build_tiny_dataset.py
# """

# import csv
# import io
# import os
# import re
# import time

# import requests
# from PIL import Image

# # ---------------------------------------------------------------------------
# # Config
# # ---------------------------------------------------------------------------

# OUTPUT_ROOT = "tiny_dataset"
# MAX_SIDE_PX = 800
# MIN_IMAGES_TO_KEEP = 15
# TARGET_LEAF = 10
# TARGET_FLOWER = 10
# REQUEST_DELAY_SEC = 1.1  # stay well under iNaturalist's rate limits
# USER_AGENT = "TinyPlantDatasetScript/1.0 (research prototype)"

# API_BASE = "https://api.inaturalist.org/v1/observations"

# # Plant Phenology annotation (term_id=12)
# PHENOLOGY_TERM_ID = 12
# FLOWERING_VALUE_ID = 13
# NO_FLOWERING_VALUE_ID = 21

# ALLOWED_LICENSES = {"cc0", "pd", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}

# # common_name -> (scientific_name, has_flower_organ)
# SPECIES = {
#     "mango":          ("Mangifera indica", True),
#     "neem":           ("Azadirachta indica", True),
#     "hibiscus":       ("Hibiscus rosa-sinensis", True),
#     "rose":           ("Rosa", True),
#     "tulsi":          ("Ocimum tenuiflorum", True),
#     "banyan":         ("Ficus benghalensis", False),
#     "marigold":       ("Tagetes", True),
#     "bougainvillea":  ("Bougainvillea", True),
#     "curry_leaf":     ("Murraya koenigii", True),
#     "money_plant":    ("Epipremnum aureum", False),
# }

# session = requests.Session()
# session.headers.update({"User-Agent": USER_AGENT})


# # ---------------------------------------------------------------------------
# # Helpers
# # ---------------------------------------------------------------------------

# def slugify(name):
#     return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# def inat_search(scientific_name, value_id, per_page=50):
#     """
#     Query iNaturalist observations for a taxon, filtered by phenology
#     annotation, research-grade only. Returns raw observation JSON list.
#     """
#     params = {
#         "taxon_name": scientific_name,
#         "photos": "true",
#         "quality_grade": "research",
#         "per_page": per_page,
#         "order_by": "votes",
#         "term_id": PHENOLOGY_TERM_ID,
#         "term_value_id": value_id,
#     }
#     r = session.get(API_BASE, params=params, timeout=30)
#     r.raise_for_status()
#     time.sleep(REQUEST_DELAY_SEC)
#     return r.json().get("results", [])


# def extract_candidates(observations):
#     """
#     From observation JSON, yield (photo_url, license_code, attribution,
#     obs_url) tuples for photos with an allowed license.
#     """
#     for obs in observations:
#         obs_url = f"https://www.inaturalist.org/observations/{obs.get('id')}"
#         for photo in obs.get("photos", []):
#             license_code = (photo.get("license_code") or "").lower()
#             if license_code not in ALLOWED_LICENSES:
#                 continue
#             url = photo.get("url", "")
#             if not url:
#                 continue
#             # thumbnails come back as .../square.jpg -- swap for a bigger size
#             large_url = url.replace("square.jp", "medium.jp").replace("square.png", "medium.png")
#             attribution = photo.get("attribution", "")
#             yield large_url, license_code, attribution, obs_url


# def download_and_resize(url, max_side=MAX_SIDE_PX):
#     try:
#         r = session.get(url, timeout=30)
#         r.raise_for_status()
#         img = Image.open(io.BytesIO(r.content))
#         img = img.convert("RGB")
#         w, h = img.size
#         scale = max_side / max(w, h)
#         if scale < 1:
#             img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
#         return img
#     except Exception as e:
#         print(f"    ! failed to download/process {url}: {e}")
#         return None


# def collect_for_organ(scientific_name, organ, value_id, target_count, out_dir):
#     os.makedirs(out_dir, exist_ok=True)

#     existing = sorted(f for f in os.listdir(out_dir) if f.lower().endswith((".jpg", ".png")))
#     if len(existing) >= target_count:
#         print(f"    {organ}: already have {len(existing)} images, skipping")
#         return len(existing)

#     print(f"    {organ}: querying iNaturalist for '{scientific_name}'")
#     observations = inat_search(scientific_name, value_id, per_page=max(target_count * 3, 60))
#     candidates = list(extract_candidates(observations))
#     print(f"    {organ}: {len(candidates)} candidate photos with open licenses")

#     saved = len(existing)
#     idx = saved + 1
#     attribution_rows = []

#     for url, license_code, attribution, obs_url in candidates:
#         if saved >= target_count:
#             break
#         img = download_and_resize(url)
#         time.sleep(REQUEST_DELAY_SEC)
#         if img is None:
#             continue

#         filename = f"{idx:03d}.jpg"
#         img.save(os.path.join(out_dir, filename), "JPEG", quality=85)
#         attribution_rows.append([filename, license_code, attribution, obs_url])
#         saved += 1
#         idx += 1
#         print(f"      saved {filename}  ({license_code})")

#     if attribution_rows:
#         csv_path = os.path.join(out_dir, "attributions.csv")
#         write_header = not os.path.exists(csv_path)
#         with open(csv_path, "a", newline="", encoding="utf-8") as f:
#             writer = csv.writer(f)
#             if write_header:
#                 writer.writerow(["filename", "license", "attribution", "source_url"])
#             writer.writerows(attribution_rows)

#     return saved


# def collect_species(common_name, scientific_name, has_flower):
#     print(f"\n=== {common_name} ({scientific_name}) ===")
#     species_dir = os.path.join(OUTPUT_ROOT, slugify(common_name))

#     results = {}

#     leaf_dir = os.path.join(species_dir, "leaf")
#     leaf_count = collect_for_organ(scientific_name, "leaf", NO_FLOWERING_VALUE_ID, TARGET_LEAF, leaf_dir)
#     results["leaf"] = leaf_count
#     if leaf_count < MIN_IMAGES_TO_KEEP:
#         print(f"    leaf: only {leaf_count} images found, removing (below {MIN_IMAGES_TO_KEEP} minimum)")
#         _remove_dir_if_small(leaf_dir, MIN_IMAGES_TO_KEEP)
#         results["leaf"] = 0

#     if has_flower:
#         flower_dir = os.path.join(species_dir, "flower")
#         flower_count = collect_for_organ(scientific_name, "flower", FLOWERING_VALUE_ID, TARGET_FLOWER, flower_dir)
#         results["flower"] = flower_count
#         if flower_count < MIN_IMAGES_TO_KEEP:
#             print(f"    flower: only {flower_count} images found, removing (below {MIN_IMAGES_TO_KEEP} minimum)")
#             _remove_dir_if_small(flower_dir, MIN_IMAGES_TO_KEEP)
#             results["flower"] = 0

#     return results


# def _remove_dir_if_small(path, min_count):
#     if not os.path.isdir(path):
#         return
#     files = [f for f in os.listdir(path) if f.lower().endswith((".jpg", ".png"))]
#     if len(files) < min_count:
#         for f in files:
#             os.remove(os.path.join(path, f))
#         attrib = os.path.join(path, "attributions.csv")
#         if os.path.exists(attrib):
#             os.remove(attrib)
#         try:
#             os.rmdir(path)
#         except OSError:
#             pass


# def dir_size_bytes(path):
#     total = 0
#     for dirpath, _, filenames in os.walk(path):
#         for f in filenames:
#             total += os.path.getsize(os.path.join(dirpath, f))
#     return total


# def human_size(num_bytes):
#     for unit in ["B", "KB", "MB", "GB"]:
#         if num_bytes < 1024:
#             return f"{num_bytes:.1f}{unit}"
#         num_bytes /= 1024
#     return f"{num_bytes:.1f}TB"


# # ---------------------------------------------------------------------------
# # Main
# # ---------------------------------------------------------------------------

# def main():
#     os.makedirs(OUTPUT_ROOT, exist_ok=True)
#     summary = {}

#     for common_name, (scientific_name, has_flower) in SPECIES.items():
#         summary[common_name] = collect_species(common_name, scientific_name, has_flower)

#     print("\n" + "=" * 60)
#     print("SUMMARY")
#     print("=" * 60)
#     grand_total = 0
#     for common_name, counts in summary.items():
#         parts = []
#         for organ, count in counts.items():
#             if count > 0:
#                 parts.append(f"{organ}={count}")
#                 grand_total += count
#         line = f"{common_name:16s} " + (", ".join(parts) if parts else "SKIPPED (not enough images)")
#         print(line)

#     total_size = dir_size_bytes(OUTPUT_ROOT)
#     print("-" * 60)
#     print(f"Total images: {grand_total}")
#     print(f"Total folder size: {human_size(total_size)}")
#     print(f"Location: {os.path.abspath(OUTPUT_ROOT)}")
#     print("Per-species attributions.csv files contain license + citation info for each image.")


# if __name__ == "__main__":
#     main()


"""
build_tiny_dataset.py
----------------------
Two modes:

  --init   Download openly-licensed leaf/flower/fruit/trunk photos from
           iNaturalist for every species in MEDICINAL_SPECIES, save
           them into the species/organ folder tree under --root, and
           write a per-species attributions.csv (filename, license,
           attribution, source observation URL) for citation.

           leaf/flower use iNaturalist's "Plant Phenology" annotation
           (flowering vs. not) as a heuristic split -- not perfect,
           spot-check results. fruit/trunk have NO equivalent
           annotation on iNaturalist, so those are pulled from general
           research-grade photos with no organ filter -- treat these
           two folders as a starting point that needs manual cleanup,
           not a clean automated split.

  (default) Scan the tree, keep ONLY medicinal species, regenerate
  metadata.csv from what's on disk, and build per-species-per-organ
  prototype embeddings using a frozen DINOv2 backbone.

Usage:
  pip install requests pillow pandas torch pillow
  python build_tiny_dataset.py --root ./ds/tiny_dataset --init
  python build_tiny_dataset.py --root ./ds/tiny_dataset --out prototypes.pt --augment 4
"""

import argparse
import csv
import io
import json
import os
import random
import time
from collections import defaultdict

import pandas as pd
import requests
import torch
from PIL import Image

from model import build_embedding_backbone, get_transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
RECOMMENDED_PHOTOS_PER_ORGAN = 10

# common_name -> scientific_name. Edit here to add/remove medicinal species.
MEDICINAL_SPECIES = {
    "neem":       "Azadirachta indica",
    "tulsi":      "Ocimum tenuiflorum",
    "curry_leaf": "Murraya koenigii",
    "banyan":     "Ficus benghalensis",
    "hibiscus":   "Hibiscus rosa-sinensis",
    "mango":      "Mangifera indica",
}

ORGANS = ["leaf", "flower", "trunk"]
ORGANS_WITH_PHENOLOGY_FILTER = {"leaf", "flower"}  # only these get the annotation heuristic

# --- iNaturalist API config ---
API_BASE = "https://api.inaturalist.org/v1/observations"
USER_AGENT = "MedicinalPlantDatasetScript/1.0 (research prototype)"
REQUEST_DELAY_SEC = 1.1  # stay well under iNaturalist's rate limits
ALLOWED_LICENSES = {"cc0", "pd", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}
MAX_SIDE_PX = 800

PHENOLOGY_TERM_ID = 12
FLOWERING_VALUE_ID = 13
NO_FLOWERING_VALUE_ID = 21

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# ---------------------------------------------------------------------------
# iNaturalist download (--init)
# ---------------------------------------------------------------------------

def inat_search(scientific_name, value_id=None, per_page=50):
    params = {
        "taxon_name": scientific_name,
        "photos": "true",
        "quality_grade": "research",
        "per_page": per_page,
        "order_by": "votes",
    }
    if value_id is not None:
        params["term_id"] = PHENOLOGY_TERM_ID
        params["term_value_id"] = value_id
    r = session.get(API_BASE, params=params, timeout=30)
    r.raise_for_status()
    time.sleep(REQUEST_DELAY_SEC)
    return r.json().get("results", [])


def extract_candidates(observations):
    for obs in observations:
        obs_url = f"https://www.inaturalist.org/observations/{obs.get('id')}"
        for photo in obs.get("photos", []):
            license_code = (photo.get("license_code") or "").lower()
            if license_code not in ALLOWED_LICENSES:
                continue
            url = photo.get("url", "")
            if not url:
                continue
            large_url = url.replace("square.jp", "medium.jp").replace("square.png", "medium.png")
            yield large_url, license_code, photo.get("attribution", ""), obs_url


def download_and_resize(url, max_side=MAX_SIDE_PX):
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        w, h = img.size
        scale = max_side / max(w, h)
        if scale < 1:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return img
    except Exception as e:
        print(f"      ! failed to download/process {url}: {e}")
        return None


def download_organ(scientific_name, organ, out_dir, target_count=RECOMMENDED_PHOTOS_PER_ORGAN):
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    if len(existing) >= target_count:
        print(f"    {organ}: already have {len(existing)} images, skipping download")
        return len(existing)

    if organ in ORGANS_WITH_PHENOLOGY_FILTER:
        value_id = FLOWERING_VALUE_ID if organ == "flower" else NO_FLOWERING_VALUE_ID
        print(f"    {organ}: querying iNaturalist (phenology-filtered) for '{scientific_name}'")
    else:
        value_id = None
        print(f"    {organ}: querying iNaturalist (NO organ filter -- '{scientific_name}', needs manual spot-check)")

    observations = inat_search(scientific_name, value_id, per_page=max(target_count * 4, 60))
    candidates = list(extract_candidates(observations))
    print(f"    {organ}: {len(candidates)} candidate photos with open licenses")

    saved = len(existing)
    idx = saved + 1
    attribution_rows = []

    for url, license_code, attribution, obs_url in candidates:
        if saved >= target_count:
            break
        img = download_and_resize(url)
        time.sleep(REQUEST_DELAY_SEC)
        if img is None:
            continue
        filename = f"{idx:03d}.jpg"
        img.save(os.path.join(out_dir, filename), "JPEG", quality=85)
        attribution_rows.append([filename, license_code, attribution, obs_url])
        saved += 1
        idx += 1
        print(f"      saved {filename}  ({license_code})")

    if attribution_rows:
        csv_path = os.path.join(out_dir, "attributions.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["filename", "license", "attribution", "source_url"])
            writer.writerows(attribution_rows)

    if saved < target_count:
        print(f"    {organ}: only found {saved}/{target_count} openly-licensed photos "
              f"-- consider adding your own to top it up")

    return saved


def init_dataset(root):
    os.makedirs(root, exist_ok=True)
    summary = {}

    for common_name, scientific_name in MEDICINAL_SPECIES.items():
        print(f"\n=== {common_name} ({scientific_name}) ===")
        species_dir = os.path.join(root, common_name)
        summary[common_name] = {}
        for organ in ORGANS:
            organ_dir = os.path.join(species_dir, organ)
            count = download_organ(scientific_name, organ, organ_dir)
            summary[common_name][organ] = count

    print("\n" + "=" * 60)
    print("[INIT] SUMMARY")
    print("=" * 60)
    grand_total = 0
    for common_name, organs in summary.items():
        parts = [f"{organ}={count}" for organ, count in organs.items()]
        grand_total += sum(organs.values())
        print(f"{common_name:16s} " + ", ".join(parts))
    print("-" * 60)
    print(f"Total images downloaded: {grand_total}")
    print(f"Location: {os.path.abspath(root)}")
    print("Each organ folder has an attributions.csv with license + citation info.")
    print("\n[INIT] IMPORTANT: trunk/ folders have no organ-specific "
          "filter on iNaturalist -- spot-check them and remove any leaf/flower "
          "photos that slipped through before building prototypes.")


# ---------------------------------------------------------------------------
# Scan + build prototypes (default mode)
# ---------------------------------------------------------------------------

def scan_and_filter(root, val_frac=0.2, seed=42):
    random.seed(seed)
    rows = []

    all_dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    skipped = [d for d in all_dirs if d not in MEDICINAL_SPECIES]
    species_dirs = [d for d in all_dirs if d in MEDICINAL_SPECIES]

    if skipped:
        print(f"[SCAN] excluding non-medicinal folders: {skipped}")
    print(f"[SCAN] including {len(species_dirs)} medicinal species: {species_dirs}")

    low_count_warnings = []

    for species_name in species_dirs:
        species_path = os.path.join(root, species_name)
        organ_dirs = sorted(d for d in os.listdir(species_path) if os.path.isdir(os.path.join(species_path, d)))
        if not organ_dirs:
            print(f"[SCAN][WARN] {species_name}: no organ subfolders, skipping")
            continue

        species_rows = []
        for organ in organ_dirs:
            organ_path = os.path.join(species_path, organ)
            files = sorted(f for f in os.listdir(organ_path) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
            if 0 < len(files) < RECOMMENDED_PHOTOS_PER_ORGAN:
                low_count_warnings.append(f"{species_name}/{organ}: only {len(files)} photos")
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

    if low_count_warnings:
        print(f"\n[SCAN][WARN] {len(low_count_warnings)} organ folder(s) below the "
              f"recommended {RECOMMENDED_PHOTOS_PER_ORGAN} photos:")
        for w in low_count_warnings:
            print(f"  - {w}")

    return pd.DataFrame(rows)


def build_prototypes(root, csv_path, split, augment, out_path, val_frac):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PROTO] device={device}")

    df_full = scan_and_filter(root, val_frac)
    if df_full.empty:
        print("[PROTO][ERROR] no images found for any medicinal species -- run with --init first.")
        return

    df_full.to_csv(csv_path, index=False)
    print(f"[SCAN] wrote {len(df_full)} rows to {csv_path}")

    df = df_full[df_full["split"] == split].reset_index(drop=True)
    print(f"[PROTO] {len(df)} images in split={split}")

    backbone = build_embedding_backbone(device)
    eval_tf = get_transforms(train=False)
    aug_tf = get_transforms(train=True)

    sums = defaultdict(lambda: torch.zeros(backbone.embed_dim))
    counts = defaultdict(int)
    species_names = {}

    for i, row in df.iterrows():
        img_path = os.path.join(root, row["filename"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            print(f"[PROTO][WARN] skipping row {i} ({img_path}): {e}")
            continue

        species_id = row["species_id"]
        organ = row["organ"]
        species_names[species_id] = row["species_name"]

        views = [eval_tf(image)] if augment <= 1 else [eval_tf(image)] + [aug_tf(image) for _ in range(augment - 1)]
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
        for key, total in sums.items() if counts[key] > 0
    }

    all_species = set(df_full["species_id"])
    covered_species = {sid for sid, organ in prototypes if organ == "all"}
    skipped_species = all_species - covered_species
    if skipped_species:
        print(f"[PROTO][WARN] no usable train-split images for species: {skipped_species}")

    torch.save({"prototypes": prototypes, "species_names": species_names, "embed_dim": backbone.embed_dim}, out_path)

    with open(out_path + ".labels.json", "w") as f:
        json.dump({"species_names": species_names}, f, indent=2)

    print(f"[PROTO] saved {len(prototypes)} prototype vectors to {out_path} ({len(species_names)} medicinal species)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to species/organ/image.jpg tree")
    ap.add_argument("--init", action="store_true",
                     help="download openly-licensed photos from iNaturalist and exit")
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--split", default="train")
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--out", default="prototypes.pt")
    ap.add_argument("--val_frac", type=float, default=0.2)
    args = ap.parse_args()

    if args.init:
        init_dataset(args.root)
        return

    build_prototypes(args.root, args.csv, args.split, args.augment, args.out, args.val_frac)


if __name__ == "__main__":
    main()

# run:
# python build_tiny_dataset.py --root .\ds\tiny_dataset --init
# python build_tiny_dataset.py --root .\ds\tiny_dataset --out prototypes.pt --augment 4
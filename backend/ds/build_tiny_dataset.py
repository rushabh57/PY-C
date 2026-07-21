#!/usr/bin/env python3
"""
build_tiny_dataset.py  (iNaturalist edition)

Collects openly-licensed leaf/flower images for a small set of plant species
from iNaturalist, resizes them, and organizes them into:

    tiny_dataset/
      <species>/
        leaf/001.jpg ...
        flower/001.jpg ...

Only photos with a permissive license (CC0, PD, CC-BY, CC-BY-SA, CC-BY-NC,
CC-BY-NC-SA) are kept. An attributions.csv is written per species so you
can properly cite each image in a paper.

Organ split heuristic: iNaturalist observations can carry a "Plant
Phenology" annotation (Flowering / No evidence of flowering). We use
Flowering-annotated observations for flower/ and non-flowering ones for
leaf/. It's an approximation, not perfect -- spot-check the results.

Usage:
    pip install requests pillow
    python build_tiny_dataset.py
"""

import csv
import io
import os
import re
import time

import requests
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OUTPUT_ROOT = "tiny_dataset"
MAX_SIDE_PX = 800
MIN_IMAGES_TO_KEEP = 15
TARGET_LEAF = 10
TARGET_FLOWER = 10
REQUEST_DELAY_SEC = 1.1  # stay well under iNaturalist's rate limits
USER_AGENT = "TinyPlantDatasetScript/1.0 (research prototype)"

API_BASE = "https://api.inaturalist.org/v1/observations"

# Plant Phenology annotation (term_id=12)
PHENOLOGY_TERM_ID = 12
FLOWERING_VALUE_ID = 13
NO_FLOWERING_VALUE_ID = 21

ALLOWED_LICENSES = {"cc0", "pd", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}

# common_name -> (scientific_name, has_flower_organ)
SPECIES = {
    "mango":          ("Mangifera indica", True),
    "neem":           ("Azadirachta indica", True),
    "hibiscus":       ("Hibiscus rosa-sinensis", True),
    "rose":           ("Rosa", True),
    "tulsi":          ("Ocimum tenuiflorum", True),
    "banyan":         ("Ficus benghalensis", False),
    "marigold":       ("Tagetes", True),
    "bougainvillea":  ("Bougainvillea", True),
    "curry_leaf":     ("Murraya koenigii", True),
    "money_plant":    ("Epipremnum aureum", False),
}

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def inat_search(scientific_name, value_id, per_page=50):
    """
    Query iNaturalist observations for a taxon, filtered by phenology
    annotation, research-grade only. Returns raw observation JSON list.
    """
    params = {
        "taxon_name": scientific_name,
        "photos": "true",
        "quality_grade": "research",
        "per_page": per_page,
        "order_by": "votes",
        "term_id": PHENOLOGY_TERM_ID,
        "term_value_id": value_id,
    }
    r = session.get(API_BASE, params=params, timeout=30)
    r.raise_for_status()
    time.sleep(REQUEST_DELAY_SEC)
    return r.json().get("results", [])


def extract_candidates(observations):
    """
    From observation JSON, yield (photo_url, license_code, attribution,
    obs_url) tuples for photos with an allowed license.
    """
    for obs in observations:
        obs_url = f"https://www.inaturalist.org/observations/{obs.get('id')}"
        for photo in obs.get("photos", []):
            license_code = (photo.get("license_code") or "").lower()
            if license_code not in ALLOWED_LICENSES:
                continue
            url = photo.get("url", "")
            if not url:
                continue
            # thumbnails come back as .../square.jpg -- swap for a bigger size
            large_url = url.replace("square.jp", "medium.jp").replace("square.png", "medium.png")
            attribution = photo.get("attribution", "")
            yield large_url, license_code, attribution, obs_url


def download_and_resize(url, max_side=MAX_SIDE_PX):
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img = img.convert("RGB")
        w, h = img.size
        scale = max_side / max(w, h)
        if scale < 1:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return img
    except Exception as e:
        print(f"    ! failed to download/process {url}: {e}")
        return None


def collect_for_organ(scientific_name, organ, value_id, target_count, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    existing = sorted(f for f in os.listdir(out_dir) if f.lower().endswith((".jpg", ".png")))
    if len(existing) >= target_count:
        print(f"    {organ}: already have {len(existing)} images, skipping")
        return len(existing)

    print(f"    {organ}: querying iNaturalist for '{scientific_name}'")
    observations = inat_search(scientific_name, value_id, per_page=max(target_count * 3, 60))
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

    return saved


def collect_species(common_name, scientific_name, has_flower):
    print(f"\n=== {common_name} ({scientific_name}) ===")
    species_dir = os.path.join(OUTPUT_ROOT, slugify(common_name))

    results = {}

    leaf_dir = os.path.join(species_dir, "leaf")
    leaf_count = collect_for_organ(scientific_name, "leaf", NO_FLOWERING_VALUE_ID, TARGET_LEAF, leaf_dir)
    results["leaf"] = leaf_count
    if leaf_count < MIN_IMAGES_TO_KEEP:
        print(f"    leaf: only {leaf_count} images found, removing (below {MIN_IMAGES_TO_KEEP} minimum)")
        _remove_dir_if_small(leaf_dir, MIN_IMAGES_TO_KEEP)
        results["leaf"] = 0

    if has_flower:
        flower_dir = os.path.join(species_dir, "flower")
        flower_count = collect_for_organ(scientific_name, "flower", FLOWERING_VALUE_ID, TARGET_FLOWER, flower_dir)
        results["flower"] = flower_count
        if flower_count < MIN_IMAGES_TO_KEEP:
            print(f"    flower: only {flower_count} images found, removing (below {MIN_IMAGES_TO_KEEP} minimum)")
            _remove_dir_if_small(flower_dir, MIN_IMAGES_TO_KEEP)
            results["flower"] = 0

    return results


def _remove_dir_if_small(path, min_count):
    if not os.path.isdir(path):
        return
    files = [f for f in os.listdir(path) if f.lower().endswith((".jpg", ".png"))]
    if len(files) < min_count:
        for f in files:
            os.remove(os.path.join(path, f))
        attrib = os.path.join(path, "attributions.csv")
        if os.path.exists(attrib):
            os.remove(attrib)
        try:
            os.rmdir(path)
        except OSError:
            pass


def dir_size_bytes(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total


def human_size(num_bytes):
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}TB"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    summary = {}

    for common_name, (scientific_name, has_flower) in SPECIES.items():
        summary[common_name] = collect_species(common_name, scientific_name, has_flower)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    grand_total = 0
    for common_name, counts in summary.items():
        parts = []
        for organ, count in counts.items():
            if count > 0:
                parts.append(f"{organ}={count}")
                grand_total += count
        line = f"{common_name:16s} " + (", ".join(parts) if parts else "SKIPPED (not enough images)")
        print(line)

    total_size = dir_size_bytes(OUTPUT_ROOT)
    print("-" * 60)
    print(f"Total images: {grand_total}")
    print(f"Total folder size: {human_size(total_size)}")
    print(f"Location: {os.path.abspath(OUTPUT_ROOT)}")
    print("Per-species attributions.csv files contain license + citation info for each image.")


if __name__ == "__main__":
    main()
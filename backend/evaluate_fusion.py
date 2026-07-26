"""
evaluate_fusion.py
-------------------
Table 3 "MediOrg-XFusionNet" (Multi) row: randomly pairs a val leaf image
with a val flower image of the SAME species, runs relevance x reliability
fusion, and reports Top-1/Macro-F1/AUC/latency across pairs.

Caveat: leaf and flower photos here were NOT captured from the same
physical plant (independent iNaturalist observations), so this is an
approximation of true observation-level multi-organ evaluation, not the
real thing. State this assumption wherever these numbers are used.

Run:
  python evaluate_fusion.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt --pairs_per_species 5
"""

import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from model import build_embedding_backbone, get_transforms
from proto_infer import load_prototypes, fuse_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--prototypes", default="prototypes.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--pairs_per_species", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(args.prototypes)
    species_ids_sorted = sorted(species_names.keys())

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split]

    y_true, y_pred, prob_matrix, latencies_ms = [], [], [], []

    for species_id in species_ids_sorted:
        leaf_rows = df[(df["species_id"] == species_id) & (df["organ"] == "leaf")]
        flower_rows = df[(df["species_id"] == species_id) & (df["organ"] == "flower")]
        if leaf_rows.empty or flower_rows.empty:
            print(f"[EVAL][WARN] {species_id}: missing leaf or flower val images, skipping fusion pairs")
            continue

        for _ in range(args.pairs_per_species):
            leaf_row = leaf_rows.sample(1).iloc[0]
            flower_row = flower_rows.sample(1).iloc[0]

            img_a = Image.open(os.path.join(args.root, leaf_row["filename"])).convert("RGB")
            img_b = Image.open(os.path.join(args.root, flower_row["filename"])).convert("RGB")

            t0 = time.time()
            (top_id, top_conf, top_k), sims_a, sims_b, _ = fuse_predictions(
                backbone, img_a, "leaf", img_b, "flower", prototypes, species_names
            )
            latencies_ms.append((time.time() - t0) * 1000)

            fused_sims = {sid: (sims_a[sid] + sims_b[sid]) / 2 for sid in sims_a}
            scores = torch.tensor([fused_sims[sid] for sid in species_ids_sorted])
            probs = torch.softmax(scores * 10.0, dim=0).numpy()

            y_true.append(species_id)
            y_pred.append(top_id)
            prob_matrix.append(probs)

    top1_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    y_true_idx = [species_ids_sorted.index(t) for t in y_true]
    try:
        macro_auc = roc_auc_score(y_true_idx, np.array(prob_matrix), multi_class="ovr", average="macro")
    except ValueError as e:
        macro_auc = float("nan")
        print(f"[EVAL][WARN] AUC not computable: {e}")

    n_params_m = sum(p.numel() for p in backbone.backbone.parameters()) / 1e6
    mean_latency_ms = sum(latencies_ms) / len(latencies_ms)

    print(f"\n[EVAL] {len(y_true)} synthetic leaf+flower pairs evaluated")
    print(f"[EVAL] Top-1 accuracy : {top1_acc:.4f}")
    print(f"[EVAL] Macro-F1       : {macro_f1:.4f}")
    print(f"[EVAL] Macro AUC (OvR): {macro_auc:.4f}")
    print(f"[EVAL] Params (M)     : {n_params_m:.1f}")
    print(f"[EVAL] Latency (ms)   : {mean_latency_ms:.0f}  (per fused pair, 2 images)")
    print("\n[EVAL] Per-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("\n[TABLE ROW] Copy into Table 3:")
    print(f"| MediOrg-XFusionNet | Multi | {top1_acc*100:.1f} | {macro_f1:.3f} | "
          f"{macro_auc:.3f} | {n_params_m:.1f} | {mean_latency_ms:.0f} |")


if __name__ == "__main__":
    main()
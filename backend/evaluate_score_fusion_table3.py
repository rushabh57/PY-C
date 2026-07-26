"""
evaluate_score_fusion_table3.py
---------------------------------
Fills the "Score fusion, sum [10], [11]" Multi row in Table 3, with all five
columns: Top-1 %, Macro-F1, AUC, Params M, Latency ms.

This is the SAME method as "A2 uniform weights" in evaluate_ablation.py --
sum (average) the leaf and flower similarity scores with no learned
weighting -- so Top-1/Macro-F1 here should match that run. This script adds
the two columns the ablation script didn't compute: AUC and per-pair
latency, so the Table 3 row is complete.

Evaluated over ALL leaf-x-flower val image combinations per species (same
approach as the ablation script), not just one random pair -- same caveat
as before: leaf and flower photos are independent observations, not from
the same physical plant.

Run:
  python evaluate_score_fusion_table3.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

from model import build_embedding_backbone
from proto_infer import load_prototypes, embed_image, _species_similarities


def score_fusion_predict(sims_a, sims_b, species_ids_sorted, temperature=10.0):
    """Sum (average) fusion, no learned weighting -- same math as A2 uniform weights."""
    fused = {sid: (sims_a[sid] + sims_b[sid]) / 2 for sid in species_ids_sorted}
    scores = torch.tensor([fused[sid] for sid in species_ids_sorted])
    probs = torch.softmax(scores * temperature, dim=0)
    top_idx = int(probs.argmax())
    return species_ids_sorted[top_idx], probs.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--prototypes", default="prototypes.pt")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(args.prototypes)
    species_ids_sorted = sorted(species_names.keys())

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split].reset_index(drop=True)
    print(f"[SCORE-FUSION] {len(df)} val images, organs: {sorted(df['organ'].unique())}")

    y_true, y_pred, prob_matrix, latencies_ms = [], [], [], []

    for sid in species_ids_sorted:
        leaf_rows = df[(df["species_id"] == sid) & (df["organ"] == "leaf")]
        flower_rows = df[(df["species_id"] == sid) & (df["organ"] == "flower")]
        if leaf_rows.empty or flower_rows.empty:
            print(f"[WARN] {sid}: missing leaf or flower val images, skipped")
            continue

        for _, leaf_row in leaf_rows.iterrows():
            for _, flower_row in flower_rows.iterrows():
                img_a = Image.open(os.path.join(args.root, leaf_row["filename"])).convert("RGB")
                img_b = Image.open(os.path.join(args.root, flower_row["filename"])).convert("RGB")

                t0 = time.time()
                emb_a = embed_image(backbone, img_a)
                emb_b = embed_image(backbone, img_b)
                sims_a = _species_similarities(emb_a, prototypes, "leaf")
                sims_b = _species_similarities(emb_b, prototypes, "flower")
                top_id, probs = score_fusion_predict(sims_a, sims_b, species_ids_sorted)
                latencies_ms.append((time.time() - t0) * 1000)  # per fused pair, 2 images

                y_true.append(sid)
                y_pred.append(top_id)
                prob_matrix.append(probs)

    top1_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    y_true_idx = [species_ids_sorted.index(t) for t in y_true]
    try:
        macro_auc = roc_auc_score(y_true_idx, np.array(prob_matrix), multi_class="ovr", average="macro")
    except ValueError as e:
        macro_auc = float("nan")
        print(f"[WARN] AUC not computable: {e}")

    n_params_m = sum(p.numel() for p in backbone.backbone.parameters()) / 1e6
    mean_latency_ms = sum(latencies_ms) / len(latencies_ms)

    print(f"\n[RESULTS] {len(y_true)} leaf-x-flower combinations across "
          f"{len(set(y_true))} species")
    print(f"[RESULTS] Top-1 accuracy : {top1_acc:.4f}")
    print(f"[RESULTS] Macro-F1       : {macro_f1:.4f}")
    print(f"[RESULTS] Macro AUC (OvR): {macro_auc:.4f}")
    print(f"[RESULTS] Params (M)     : {n_params_m:.1f}")
    print(f"[RESULTS] Latency (ms)   : {mean_latency_ms:.0f}  (per fused pair, 2 images)")

    print("\n[TABLE ROW] Copy into Table 3:")
    print(f"| Score fusion, sum [10], [11] | Multi | {top1_acc*100:.1f} | {macro_f1:.3f} | "
          f"{macro_auc:.3f} | {n_params_m:.1f} | {mean_latency_ms:.0f} |")

    print("\n[NOTE] This should match A2 (uniform weights) Top-1/Macro-F1 from "
          "evaluate_ablation.py if run on the same metadata.csv/prototypes.pt -- if the "
          "numbers differ, check whether the dataset/prototypes were regenerated between runs.")


if __name__ == "__main__":
    main()
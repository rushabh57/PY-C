"""
evaluate_conditions.py
-----------------------
Table 4. Performance by organ availability and under degradation.


Fills a condition table built from what this dataset actually has: leaf,
flower, and trunk (3 organs total -- NOT 5, and there is no "bark" organ,
no blur/occlusion pipeline). Three conditions, three methods each:

  Conditions: Leaf only | Leaf and flower | All three, clean (leaf+flower+trunk)
  Methods:    Proposed (relevance x reliability fusion, generalized to N organs)
              Score fusion [10] (plain average of per-organ similarities)
              Concatenation (concat embeddings, nearest concatenated prototype)

"Mean beta of affected organ" = mean fusion weight (beta) assigned to trunk
in the "All three, clean" condition, using the Proposed method. Trunk is
treated as the "affected" organ here because it's the newest, sparsest-data
organ, so its beta tells you how much the fusion trusts it relative to
leaf+flower. Reported as "not applicable" for the single/two-organ rows
since there's no third organ to weight there.

Scope / honesty notes:
  - Only 3 organs exist (leaf, flower, trunk). There is no "bark", no
    blurred/occluded condition, and no image-corruption code -- those
    were dropped rather than faked.
  - The N-organ generalization of relevance x reliability fusion below
    follows the same formula as proto_infer.fuse_predictions (which only
    supports 2 organs) but is NOT the literal function from that file --
    it's written fresh here to handle an arbitrary organ count.
  - Species missing any of the organs needed for a given condition/method
    are skipped for that row, with a warning printed and counted in `n`.
    Small `n` = wide uncertainty; report sample sizes alongside percentages.

Run:
  python evaluate_conditions.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

from model import build_embedding_backbone
from proto_infer import load_prototypes, embed_image, _species_similarities


RELIABILITY_LAMBDA = 3.0  # same constant as proto_infer.py, kept consistent


def score_fusion_predict_n(sims_list, species_ids_sorted, temperature=10.0):
    """Score fusion [10], generalized to N organs: plain unweighted average."""
    fused = {sid: sum(sims[sid] for sims in sims_list) / len(sims_list) for sid in species_ids_sorted}
    scores = torch.tensor([fused[sid] for sid in species_ids_sorted])
    probs = torch.softmax(scores * temperature, dim=0)
    top_idx = int(probs.argmax())
    return species_ids_sorted[top_idx]


def proposed_fusion_predict_n(sims_list, species_ids_sorted, temperature=10.0):
    """Proposed relevance x reliability fusion, generalized to N organs.

    Same math as proto_infer.fuse_predictions (reliability_o from top
    per-organ similarity, beta_o = normalized reliability), extended from
    2 organs to however many are passed in. Returns the predicted species
    and the list of betas (one per organ, same order as sims_list) so
    callers can track e.g. "mean beta of trunk".
    """
    top_sims = [max(sims.values()) for sims in sims_list]
    reliabilities = [torch.exp(torch.tensor(-RELIABILITY_LAMBDA * (1 - ts))).item() for ts in top_sims]
    total_rel = sum(reliabilities)
    betas = [r / total_rel for r in reliabilities]

    fused = {
        sid: sum(betas[i] * sims_list[i][sid] for i in range(len(sims_list)))
        for sid in species_ids_sorted
    }
    scores = torch.tensor([fused[sid] for sid in species_ids_sorted])
    probs = torch.softmax(scores * temperature, dim=0)
    top_idx = int(probs.argmax())
    return species_ids_sorted[top_idx], betas


def build_concat_prototypes(prototypes, species_ids_sorted, organs):
    """Concatenate each species' prototype vectors across the given organs, in order."""
    concat_protos = {}
    skipped = []
    for sid in species_ids_sorted:
        keys = [(sid, organ) for organ in organs]
        if all(k in prototypes for k in keys):
            concat_protos[sid] = torch.cat([prototypes[k] for k in keys])
        else:
            skipped.append(sid)
    if skipped:
        print(f"[WARN] Concatenation method: species missing one of {organs}, skipped: {skipped}")
    return concat_protos


def concat_predict_n(embs, concat_protos, species_ids_sorted, temperature=10.0):
    """Concatenation baseline, generalized to N organs: cosine similarity of
    concatenated query vs concatenated prototypes."""
    query_concat = torch.cat(embs)
    valid_ids = [sid for sid in species_ids_sorted if sid in concat_protos]
    sims = {}
    for sid in valid_ids:
        sims[sid] = F.cosine_similarity(query_concat.unsqueeze(0), concat_protos[sid].unsqueeze(0)).item()
    scores = torch.tensor([sims[sid] for sid in valid_ids])
    probs = torch.softmax(scores * temperature, dim=0)
    top_idx = int(probs.argmax())
    return valid_ids[top_idx]


def evaluate_leaf_only(df, root, backbone, prototypes, species_ids_sorted):
    """Leaf-only condition: single-organ inference. Concatenation is N/A here."""
    leaf_df = df[df["organ"] == "leaf"].reset_index(drop=True)
    y_true, pred_proposed, pred_scorefusion = [], [], []

    for _, row in leaf_df.iterrows():
        img = Image.open(os.path.join(root, row["filename"])).convert("RGB")
        emb = embed_image(backbone, img)
        sims = _species_similarities(emb, prototypes, "leaf")

        scores = torch.tensor([sims[sid] for sid in species_ids_sorted])
        probs = torch.softmax(scores * 10.0, dim=0)
        top_id = species_ids_sorted[int(probs.argmax())]

        y_true.append(row["species_id"])
        pred_proposed.append(top_id)     # single organ: fusion reduces to plain similarity
        pred_scorefusion.append(top_id)  # same reduction for score fusion with one organ

    top1_proposed = sum(t == p for t, p in zip(y_true, pred_proposed)) / len(y_true)
    top1_scorefusion = sum(t == p for t, p in zip(y_true, pred_scorefusion)) / len(y_true)

    return {
        "Proposed": top1_proposed * 100,
        "Score fusion [10]": top1_scorefusion * 100,
        "Concatenation": None,  # nothing to concatenate with one organ
        "mean_beta_trunk": None,  # trunk not involved in this condition
        "n": len(y_true),
    }


def evaluate_multi_organ(df, root, backbone, prototypes, species_ids_sorted, organs, seed=42):
    """Multi-organ condition for an arbitrary list of organs (e.g. ["leaf","flower"]
    or ["leaf","flower","trunk"]). Pairs same-species images across all listed organs
    (same caveat as evaluate_fusion.py: independent photos, not the same physical
    plant) and compares Proposed / Score fusion / Concatenation.

    If "trunk" is among the organs, tracks the mean Proposed-method beta assigned
    to trunk across all evaluated species (the "mean beta of affected organ" column).
    """
    concat_protos = build_concat_prototypes(prototypes, species_ids_sorted, organs)

    y_true, pred_proposed, pred_scorefusion, pred_concat = [], [], [], []
    trunk_betas = []
    trunk_idx = organs.index("trunk") if "trunk" in organs else None

    for sid in species_ids_sorted:
        rows_per_organ = {}
        missing = False
        for organ in organs:
            rows = df[(df["species_id"] == sid) & (df["organ"] == organ)]
            if rows.empty:
                missing = True
                break
            rows_per_organ[organ] = rows.sample(1, random_state=seed).iloc[0]
        if missing:
            print(f"[WARN] {sid}: missing one of {organs}, skipped for this condition")
            continue

        imgs = [Image.open(os.path.join(root, rows_per_organ[o]["filename"])).convert("RGB") for o in organs]
        embs = [embed_image(backbone, img) for img in imgs]
        sims_list = [_species_similarities(emb, prototypes, organ) for emb, organ in zip(embs, organs)]

        top_id_proposed, betas = proposed_fusion_predict_n(sims_list, species_ids_sorted)
        top_id_scorefusion = score_fusion_predict_n(sims_list, species_ids_sorted)
        top_id_concat = concat_predict_n(embs, concat_protos, species_ids_sorted)

        y_true.append(sid)
        pred_proposed.append(top_id_proposed)
        pred_scorefusion.append(top_id_scorefusion)
        pred_concat.append(top_id_concat)
        if trunk_idx is not None:
            trunk_betas.append(betas[trunk_idx])

    if len(y_true) == 0:
        return {"Proposed": None, "Score fusion [10]": None, "Concatenation": None,
                "mean_beta_trunk": None, "n": 0}

    top1_proposed = sum(t == p for t, p in zip(y_true, pred_proposed)) / len(y_true)
    top1_scorefusion = sum(t == p for t, p in zip(y_true, pred_scorefusion)) / len(y_true)
    top1_concat = sum(t == p for t, p in zip(y_true, pred_concat)) / len(y_true)
    mean_beta_trunk = (sum(trunk_betas) / len(trunk_betas)) if trunk_betas else None

    return {
        "Proposed": top1_proposed * 100,
        "Score fusion [10]": top1_scorefusion * 100,
        "Concatenation": top1_concat * 100,
        "mean_beta_trunk": mean_beta_trunk,
        "n": len(y_true),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--prototypes", default="prototypes.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(args.prototypes)
    species_ids_sorted = sorted(species_names.keys())

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split].reset_index(drop=True)

    organs_present = sorted(df["organ"].unique())
    print(f"[COND-EVAL] {len(df)} val images across organs: {organs_present}")

    leaf_only = evaluate_leaf_only(df, args.root, backbone, prototypes, species_ids_sorted)
    leaf_flower = evaluate_multi_organ(df, args.root, backbone, prototypes, species_ids_sorted,
                                        ["leaf", "flower"], args.seed)
    all_three = evaluate_multi_organ(df, args.root, backbone, prototypes, species_ids_sorted,
                                      ["leaf", "flower", "trunk"], args.seed)

    def fmt(v):
        return f"{v:.1f}" if v is not None else "N/A"

    def fmt_beta(v):
        return f"{v:.3f}" if v is not None else "not applicable"

    print(f"\n[RESULTS] Leaf only  (n={leaf_only['n']})")
    print(f"  Proposed Top-1 %          : {fmt(leaf_only['Proposed'])}")
    print(f"  Score fusion [10] Top-1 % : {fmt(leaf_only['Score fusion [10]'])}")
    print(f"  Concatenation Top-1 %     : N/A (single organ)")

    print(f"\n[RESULTS] Leaf and flower  (n={leaf_flower['n']})")
    print(f"  Proposed Top-1 %          : {fmt(leaf_flower['Proposed'])}")
    print(f"  Score fusion [10] Top-1 % : {fmt(leaf_flower['Score fusion [10]'])}")
    print(f"  Concatenation Top-1 %     : {fmt(leaf_flower['Concatenation'])}")

    print(f"\n[RESULTS] All three, clean (leaf+flower+trunk)  (n={all_three['n']})")
    print(f"  Proposed Top-1 %          : {fmt(all_three['Proposed'])}")
    print(f"  Score fusion [10] Top-1 % : {fmt(all_three['Score fusion [10]'])}")
    print(f"  Concatenation Top-1 %     : {fmt(all_three['Concatenation'])}")
    print(f"  Mean beta of trunk        : {fmt_beta(all_three['mean_beta_trunk'])}")

    print("\n[TABLE ROWS] Copy into your condition table (3 organs: leaf, flower, trunk):")
    print(f"| Leaf only | {fmt(leaf_only['Proposed'])} | {fmt(leaf_only['Score fusion [10]'])} | N/A | not applicable |")
    print(f"| Leaf and flower | {fmt(leaf_flower['Proposed'])} | {fmt(leaf_flower['Score fusion [10]'])} | "
          f"{fmt(leaf_flower['Concatenation'])} | not applicable |")
    print(f"| All three, clean | {fmt(all_three['Proposed'])} | {fmt(all_three['Score fusion [10]'])} | "
          f"{fmt(all_three['Concatenation'])} | {fmt_beta(all_three['mean_beta_trunk'])} |")

    print("\n[NOTE] Sample sizes (n) are small for a research table -- report them alongside "
          "the percentages, not just the percentages alone. Rows with n<5 should be labeled "
          "as indicative, not conclusive.")


if __name__ == "__main__":
    main()
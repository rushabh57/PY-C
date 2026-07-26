"""
evaluate_ablation.py
----------------------
Table 5. Ablation results and calibration, complete-organ scenario.


Fills the ablation table (A0, A1, A2, A3, A6, A7, A8, Leaf-only baseline)
using what is ACTUALLY implemented in this codebase. Read this before
copying numbers into a paper -- several rows are, by construction,
identical to each other because the underlying mechanism they're meant
to ablate doesn't exist in the current pipeline.

WHAT'S REAL vs WHAT'S A NAMED DUPLICATE
  A0  full framework        -> real: current fusion, beta from reliability, lambda=3.0
  A1  lambda=0, attention only -> MATHEMATICALLY IDENTICAL TO A2. proto_infer.py's
                                   fuse_predictions only ever computes reliability r_o;
                                   there is no separate relevance/attention term a_o
                                   anywhere in the code, despite the docstring describing
                                   one. Setting lambda=0 collapses reliability to uniform,
                                   which is exactly what A2 already is. Printed anyway,
                                   clearly labeled, so you can see this in the raw output
                                   rather than have it silently hidden.
  A2  uniform weights        -> real: beta = 1/N per organ, no learned weighting at all
  A3  no self-attention      -> IDENTICAL TO A0. No self-attention module exists in this
                                 pipeline (prototype cosine-similarity matching only), so
                                 there is nothing to remove.
  A6  no organ dropout       -> IDENTICAL TO A0. No organ-dropout training/inference path
                                 exists anywhere in this codebase.
  A7  MC-dropout variant     -> NOT COMPUTABLE. No dropout layers or multi-pass stochastic
                                 sampling exist anywhere in this pipeline (the frozen DINOv2
                                 backbone and the prototype matcher are both deterministic).
                                 Reported as N/A rather than fabricated.
  A8  CNN-only encoders      -> real, but SINGLE-ORGAN ONLY: your baseline_gap.pt was only
                                 ever trained on leaf images. This row swaps DINOv2 for that
                                 EfficientNet-B0+GAP encoder on leaf, exactly like your
                                 existing "CNN with GAP" Table 3 row. It does NOT test a
                                 CNN-only fusion path, because no flower/multi-organ CNN
                                 encoder has been trained.
  Leaf-only baseline         -> real: single-organ inference across ALL species with leaf
                                 val data (broader population than the leaf+flower subset
                                 used for A0/A1/A2/A3/A6, since not every species has both
                                 organs -- this is noted in the printed output).

METHODOLOGY NOTES
  - A0/A1/A2/A3/A6 are evaluated over ALL leaf-x-flower val image COMBINATIONS per species
    (not just one random pair), since the current dataset has multiple val images per organ
    per species. This gives a much larger, more defensible n than pairing one random image
    per species. Same caveat as before: leaf and flower photos are independent observations,
    not from the same physical plant.
  - ECE (Expected Calibration Error): standard 10-bin |accuracy - confidence| weighted average.
  - Acc @ X% coverage: keep only the X% highest-confidence predictions, report accuracy on
    that subset (selective prediction / abstention framing).
  - Species missing leaf or flower val images are excluded from the leaf+flower rows and
    printed as skipped -- never silently dropped.

Run:
  python evaluate_ablation.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt --gap_checkpoint baseline_gap.pt
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

from model import build_embedding_backbone
from proto_infer import load_prototypes, embed_image, _species_similarities
from train_baseline_gap import GAPClassifier, get_transform


# ---------------------------------------------------------------------------
# Fusion mechanics (mirrors proto_infer.py's actual implementation, generalized
# to a variable lambda so A0/A1/A2 can share one code path)
# ---------------------------------------------------------------------------

def reliability_betas(sims_list, lam):
    """beta_o = normalized reliability, r_o = exp(-lambda * (1 - top_sim_o)).
    lambda=0 collapses every organ's reliability to exp(0)=1, i.e. uniform beta --
    this is why A1 (lambda=0) and A2 (explicit uniform) can't be distinguished
    with the current code."""
    if lam == 0:
        n = len(sims_list)
        return [1.0 / n] * n
    top_sims = [max(sims.values()) for sims in sims_list]
    rels = [torch.exp(torch.tensor(-lam * (1 - ts))).item() for ts in top_sims]
    total = sum(rels)
    return [r / total for r in rels]


def fuse_predict(sims_list, species_ids_sorted, lam, temperature=10.0):
    betas = reliability_betas(sims_list, lam)
    fused = {
        sid: sum(betas[i] * sims_list[i][sid] for i in range(len(sims_list)))
        for sid in species_ids_sorted
    }
    scores = torch.tensor([fused[sid] for sid in species_ids_sorted])
    probs = torch.softmax(scores * temperature, dim=0)
    top_idx = int(probs.argmax())
    return species_ids_sorted[top_idx], probs[top_idx].item()


# ---------------------------------------------------------------------------
# Calibration / selective-prediction metrics
# ---------------------------------------------------------------------------

def compute_ece(confidences, corrects, n_bins=10):
    confidences = np.array(confidences)
    corrects = np.array(corrects, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = corrects[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return ece


def acc_at_coverage(confidences, corrects, coverage):
    if len(confidences) == 0:
        return float("nan")
    order = np.argsort(-np.array(confidences))
    k = max(1, int(round(len(order) * coverage)))
    top_idx = order[:k]
    return np.array(corrects)[top_idx].mean()


def summarize(y_true, y_pred, confidences, species_ids_sorted):
    if len(y_true) == 0:
        return {"Top-1 %": None, "Macro-F1": None, "ECE": None, "Acc@90%": None, "Acc@80%": None, "n": 0}
    corrects = [t == p for t, p in zip(y_true, y_pred)]
    top1 = sum(corrects) / len(corrects) * 100
    labels_present = sorted(set(y_true) | set(y_pred))
    macro_f1 = f1_score(y_true, y_pred, labels=labels_present, average="macro")
    ece = compute_ece(confidences, corrects)
    acc90 = acc_at_coverage(confidences, corrects, 0.90) * 100
    acc80 = acc_at_coverage(confidences, corrects, 0.80) * 100
    return {"Top-1 %": top1, "Macro-F1": macro_f1, "ECE": ece, "Acc@90%": acc90, "Acc@80%": acc80, "n": len(y_true)}


# ---------------------------------------------------------------------------
# Precompute similarities once, reuse across A0/A1/A2/A3/A6 (same embeddings,
# different lambda -- avoids re-running the DINOv2 forward pass repeatedly)
# ---------------------------------------------------------------------------

def precompute_leaf_flower_sims(df, root, backbone, prototypes, species_ids_sorted):
    pairs = []  # list of (species_id, sims_leaf, sims_flower)
    for sid in species_ids_sorted:
        leaf_rows = df[(df["species_id"] == sid) & (df["organ"] == "leaf")]
        flower_rows = df[(df["species_id"] == sid) & (df["organ"] == "flower")]
        if leaf_rows.empty or flower_rows.empty:
            print(f"[WARN] {sid}: missing leaf or flower val images, skipped for leaf+flower rows")
            continue
        leaf_embs = [embed_image(backbone, Image.open(os.path.join(root, r["filename"])).convert("RGB"))
                     for _, r in leaf_rows.iterrows()]
        flower_embs = [embed_image(backbone, Image.open(os.path.join(root, r["filename"])).convert("RGB"))
                       for _, r in flower_rows.iterrows()]
        leaf_sims = [_species_similarities(e, prototypes, "leaf") for e in leaf_embs]
        flower_sims = [_species_similarities(e, prototypes, "flower") for e in flower_embs]
        for sims_a in leaf_sims:
            for sims_b in flower_sims:
                pairs.append((sid, sims_a, sims_b))
    return pairs


def run_fusion_variant(pairs, species_ids_sorted, lam):
    y_true, y_pred, confidences = [], [], []
    for sid, sims_a, sims_b in pairs:
        pred, conf = fuse_predict([sims_a, sims_b], species_ids_sorted, lam)
        y_true.append(sid)
        y_pred.append(pred)
        confidences.append(conf)
    return summarize(y_true, y_pred, confidences, species_ids_sorted)


# ---------------------------------------------------------------------------
# Leaf-only baseline (broader species population than the leaf+flower subset)
# ---------------------------------------------------------------------------

def run_leaf_only_baseline(df, root, backbone, prototypes, species_ids_sorted):
    leaf_df = df[df["organ"] == "leaf"].reset_index(drop=True)
    y_true, y_pred, confidences = [], [], []
    for _, row in leaf_df.iterrows():
        img = Image.open(os.path.join(root, row["filename"])).convert("RGB")
        emb = embed_image(backbone, img)
        sims = _species_similarities(emb, prototypes, "leaf")
        scores = torch.tensor([sims[sid] for sid in species_ids_sorted])
        probs = torch.softmax(scores * 10.0, dim=0)
        top_idx = int(probs.argmax())
        y_true.append(row["species_id"])
        y_pred.append(species_ids_sorted[top_idx])
        confidences.append(probs[top_idx].item())
    return summarize(y_true, y_pred, confidences, species_ids_sorted)


# ---------------------------------------------------------------------------
# A8: CNN-only encoder (GAP-CNN), leaf only -- the only organ it was trained on
# ---------------------------------------------------------------------------

def run_cnn_only_encoder(df, root, gap_checkpoint, device):
    if not os.path.exists(gap_checkpoint):
        print(f"[WARN] {gap_checkpoint} not found -- A8 (CNN-only encoders) skipped")
        return {"Top-1 %": None, "Macro-F1": None, "ECE": None, "Acc@90%": None, "Acc@80%": None, "n": 0}

    ckpt = torch.load(gap_checkpoint, map_location=device)
    model = GAPClassifier(len(ckpt["species_to_idx"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    idx_to_species = ckpt["idx_to_species"]
    transform = get_transform(train=False)

    leaf_df = df[df["organ"] == "leaf"].reset_index(drop=True)
    y_true, y_pred, confidences = [], [], []
    for _, row in leaf_df.iterrows():
        if row["species_id"] not in ckpt["species_to_idx"]:
            continue  # CNN checkpoint was trained on fewer classes than exist in metadata.csv now
        img = Image.open(os.path.join(root, row["filename"])).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        y_true.append(row["species_id"])
        y_pred.append(idx_to_species[pred_idx])
        confidences.append(float(probs.max()))

    species_ids_sorted = sorted(ckpt["species_to_idx"].keys())
    result = summarize(y_true, y_pred, confidences, species_ids_sorted)
    if result["n"] < leaf_df.shape[0]:
        print(f"[WARN] A8: checkpoint only covers {len(species_ids_sorted)} of the species in "
              f"metadata.csv -- retrain baseline_gap.pt on the current data if you need full coverage")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--prototypes", default="prototypes.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--gap_checkpoint", default="baseline_gap.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(args.prototypes)
    species_ids_sorted = sorted(species_names.keys())

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split].reset_index(drop=True)
    print(f"[ABLATION] {len(df)} val images, organs present: {sorted(df['organ'].unique())}, "
          f"{df['species_id'].nunique()} species")

    print("\n[STEP] Embedding all leaf/flower val images once (reused across A0/A1/A2/A3/A6)...")
    pairs = precompute_leaf_flower_sims(df, args.root, backbone, prototypes, species_ids_sorted)
    print(f"[STEP] {len(pairs)} leaf-x-flower combinations built across "
          f"{len(set(p[0] for p in pairs))} species")

    a0 = run_fusion_variant(pairs, species_ids_sorted, lam=3.0)
    a1 = run_fusion_variant(pairs, species_ids_sorted, lam=0.0)   # == A2, see module docstring
    a2 = run_fusion_variant(pairs, species_ids_sorted, lam=0.0)   # explicit uniform
    a3 = a0  # no self-attention module exists to remove -- identical to A0 by construction
    a6 = a0  # no organ-dropout path exists -- identical to A0 by construction
    a7 = {"Top-1 %": None, "Macro-F1": None, "ECE": None, "Acc@90%": None, "Acc@80%": None, "n": 0}  # not computable

    leaf_only = run_leaf_only_baseline(df, args.root, backbone, prototypes, species_ids_sorted)
    a8 = run_cnn_only_encoder(df, args.root, args.gap_checkpoint, device)

    rows = [
        ("A0 full framework", a0),
        ("A1 lambda=0, attention only (== A2, see notes)", a1),
        ("A2 uniform weights", a2),
        ("A3 no self-attention (== A0, see notes)", a3),
        ("A6 no organ dropout (== A0, see notes)", a6),
        ("A7 MC-dropout variant (not computable)", a7),
        ("A8 CNN-only encoders (leaf only)", a8),
        ("Leaf-only baseline", leaf_only),
    ]

    def fmt(v, decimals=1):
        return f"{v:.{decimals}f}" if v is not None else "N/A"

    print("\n[RESULTS]")
    for name, r in rows:
        print(f"\n{name}  (n={r['n']})")
        print(f"  Top-1 %          : {fmt(r['Top-1 %'])}")
        print(f"  Macro-F1         : {fmt(r['Macro-F1'], 3)}")
        print(f"  ECE              : {fmt(r['ECE'], 3)}")
        print(f"  Acc @ 90% cov    : {fmt(r['Acc@90%'])}")
        print(f"  Acc @ 80% cov    : {fmt(r['Acc@80%'])}")

    print("\n[TABLE ROWS] Copy into your ablation table:")
    for name, r in rows:
        print(f"| {name} | {fmt(r['Top-1 %'])} | {fmt(r['Macro-F1'], 3)} | {fmt(r['ECE'], 3)} | "
              f"{fmt(r['Acc@90%'])} | {fmt(r['Acc@80%'])} |")

    print("\n[REQUIRED CAVEAT] A1==A2 and A3,A6==A0 are not independent findings -- they are the "
          "same computation under a different label, because the corresponding architectural "
          "components (separate relevance/attention term, self-attention module, organ-dropout "
          "path) were never implemented in this codebase. State this plainly in your ablation "
          "discussion rather than presenting five distinct numbers as five distinct findings.")


if __name__ == "__main__":
    main()
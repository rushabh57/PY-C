"""
evaluate.py
-----------
Table 3. Comparison against single-organ and prior multi-organ methods, mean over three seeds, complete-organ scenario.

Computes Top-1, Macro-F1, macro-averaged one-vs-rest AUC, backbone
param count, and mean per-image latency -- the columns your Table 3
"Proposed encoder, single branch" rows need.

--organ leaf    -> single-branch Leaf row
--organ flower  -> single-branch Flower row
(no --organ)    -> all val images regardless of organ (not a Table 3 row by itself)

Run:
  python evaluate.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt --organ leaf
  python evaluate.py --csv metadata.csv --root ./ds/tiny_dataset --prototypes prototypes.pt --organ flower
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from train_baseline_gap import GAPClassifier, get_transform

from model import build_embedding_backbone, get_transforms
from proto_infer import load_prototypes, embed_image, _species_similarities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--prototypes", default="prototypes.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--organ", default=None, help="filter to one organ, e.g. leaf or flower")
    # gaps
    ap.add_argument("--model", default="prototype", choices=["prototype", "gap_cnn"])
    ap.add_argument("--gap_checkpoint", default="baseline_gap.pt")
    
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(args.prototypes)
    species_ids_sorted = sorted(species_names.keys())

    df = pd.read_csv(args.csv)
    df = df[df["split"] == args.split]
    if args.organ:
        df = df[df["organ"] == args.organ]
    df = df.reset_index(drop=True)
    print(f"[EVAL] {len(df)} images  split={args.split}  organ={args.organ or 'ALL'}")

    y_true, y_pred, prob_matrix, latencies_ms = [], [], [], []

    for i, row in df.iterrows():
        img_path = os.path.join(args.root, row["filename"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            print(f"[EVAL][WARN] skipping {img_path}: {e}")
            continue

        t0 = time.time()
        query_emb = embed_image(backbone, image)
        sims = _species_similarities(query_emb, prototypes, row["organ"])
        latencies_ms.append((time.time() - t0) * 1000)

        scores = torch.tensor([sims[sid] for sid in species_ids_sorted])
        probs = torch.softmax(scores * 10.0, dim=0).numpy()

        y_true.append(row["species_id"])
        y_pred.append(species_ids_sorted[int(probs.argmax())])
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

    # if args.model == "gap_cnn":
    #     ckpt = torch.load(args.gap_checkpoint, map_location=device)
    #     model = GAPClassifier(len(ckpt["species_to_idx"])).to(device)
    #     model.load_state_dict(ckpt["model_state"])
    #     model.eval()
    #     idx_to_species = ckpt["idx_to_species"]
    #     transform = get_transform(train=False)

    #     y_true, y_pred, confidences, prob_matrix, latencies_ms = [], [], [], [], []
    #     for i, row in df.iterrows():
    #         img_path = os.path.join(args.root, row["filename"])
    #         image = Image.open(img_path).convert("RGB")
    #         x = transform(image).unsqueeze(0).to(device)

    #         t0 = time.time()
    #         with torch.no_grad():
    #             logits = model(x)
    #             probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    #         latencies_ms.append((time.time() - t0) * 1000)

    #         pred_idx = int(probs.argmax())
    #         y_true.append(row["species_id"])
    #         y_pred.append(idx_to_species[pred_idx])
    #         confidences.append(float(probs.max()))
    #         prob_matrix.append(probs)

    #     n_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6  # trainable head only
    #     # report full model size too, since that's what actually runs at inference
    #     n_params_m_full = sum(p.numel() for p in model.parameters()) / 1e6

    #     top1_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    #     macro_f1 = f1_score(y_true, y_pred, average="macro")
    #     try:
    #         macro_auc = roc_auc_score(
    #             [list(ckpt["species_to_idx"].keys()).index(t) if t in ckpt["species_to_idx"] else -1 for t in y_true],
    #             np.array(prob_matrix), multi_class="ovr", average="macro")
    #     except ValueError as e:
    #         macro_auc = float("nan")
    #         print(f"[EVAL][WARN] AUC not computable: {e}")

    #     print(f"\n[EVAL] Top-1 accuracy : {top1_acc:.4f}")
    #     print(f"[EVAL] Macro-F1       : {macro_f1:.4f}")
    #     print(f"[EVAL] Macro AUC (OvR): {macro_auc:.4f}")
    #     print(f"[EVAL] Params (M)     : {n_params_m_full:.1f}  ({n_params_m:.3f}M trainable)")
    #     print(f"[EVAL] Latency (ms)   : {sum(latencies_ms)/len(latencies_ms):.0f}")
    #     print("\n[EVAL] Per-class report:")
    #     print(classification_report(y_true, y_pred, zero_division=0))
    #     print("\n[TABLE ROW] Copy into Table 3:")
    #     print(f"| CNN with GAP [2] (same-data ablation) | {args.organ} | "
    #           f"{top1_acc*100:.1f} | {macro_f1:.3f} | {macro_auc:.3f} | "
    #           f"{n_params_m_full:.1f} | {sum(latencies_ms)/len(latencies_ms):.0f} |")
    #     return
        
    # print(f"\n[EVAL] Top-1 accuracy : {top1_acc:.4f}")
    # print(f"[EVAL] Macro-F1       : {macro_f1:.4f}")
    # print(f"[EVAL] Macro AUC (OvR): {macro_auc:.4f}")
    # print(f"[EVAL] Params (M)     : {n_params_m:.1f}")
    # print(f"[EVAL] Latency (ms)   : {mean_latency_ms:.0f}  (mean over {len(latencies_ms)} images, cold DINOv2 load excluded)")
    # print("\n[EVAL] Per-class report:")
    # print(classification_report(y_true, y_pred, zero_division=0))

    # print("\n[TABLE ROW] Copy into Table 3:")
    # print(f"| Proposed encoder, single branch | {args.organ or 'ALL'} | "
    #       f"{top1_acc*100:.1f} | {macro_f1:.3f} | {macro_auc:.3f} | "
    #       f"{n_params_m:.1f} | {mean_latency_ms:.0f} |")



    if args.model == "gap_cnn":
        ckpt = torch.load(args.gap_checkpoint, map_location=device)
        model = GAPClassifier(len(ckpt["species_to_idx"])).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        idx_to_species = ckpt["idx_to_species"]
        transform = get_transform(train=False)

        y_true, y_pred, confidences, prob_matrix, latencies_ms = [], [], [], [], []
        for i, row in df.iterrows():
            img_path = os.path.join(args.root, row["filename"])
            image = Image.open(img_path).convert("RGB")
            x = transform(image).unsqueeze(0).to(device)

            t0 = time.time()
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            latencies_ms.append((time.time() - t0) * 1000)

            pred_idx = int(probs.argmax())
            y_true.append(row["species_id"])
            y_pred.append(idx_to_species[pred_idx])
            confidences.append(float(probs.max()))
            prob_matrix.append(probs)

        n_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6  # trainable head only
        # report full model size too, since that's what actually runs at inference
        n_params_m_full = sum(p.numel() for p in model.parameters()) / 1e6

        top1_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        try:
            macro_auc = roc_auc_score(
                [list(ckpt["species_to_idx"].keys()).index(t) if t in ckpt["species_to_idx"] else -1 for t in y_true],
                np.array(prob_matrix), multi_class="ovr", average="macro")
        except ValueError as e:
            macro_auc = float("nan")
            print(f"[EVAL][WARN] AUC not computable: {e}")

        print(f"\n[EVAL] Top-1 accuracy : {top1_acc:.4f}")
        print(f"[EVAL] Macro-F1       : {macro_f1:.4f}")
        print(f"[EVAL] Macro AUC (OvR): {macro_auc:.4f}")
        print(f"[EVAL] Params (M)     : {n_params_m_full:.1f}  ({n_params_m:.3f}M trainable)")
        print(f"[EVAL] Latency (ms)   : {sum(latencies_ms)/len(latencies_ms):.0f}")
        print("\n[EVAL] Per-class report:")
        print(classification_report(y_true, y_pred, zero_division=0))
        print("\n[TABLE ROW] Copy into Table 3:")
        print(f"| CNN with GAP [2] (same-data ablation) | {args.organ} | "
              f"{top1_acc*100:.1f} | {macro_f1:.3f} | {macro_auc:.3f} | "
              f"{n_params_m_full:.1f} | {sum(latencies_ms)/len(latencies_ms):.0f} |")
        return

if __name__ == "__main__":
    main()

# cd C:\Users\ppbha\OneDrive\Desktop\PY-C\backend
# python evaluate.py --csv metadata.csv --root .\ds\tiny_dataset --prototypes prototypes.pt --organ leaf
# python evaluate.py --csv metadata.csv --root .\ds\tiny_dataset --prototypes prototypes.pt --organ flower
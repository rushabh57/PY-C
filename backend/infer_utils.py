"""
infer_utils.py
--------------
Single-image prediction + confidence-weighted multi-organ fusion.

Fusion logic:
  Each organ image produces a softmax probability vector.
  We combine them as a weighted average where weight = confidence * organ_reliability.
  organ_reliability is a static prior — flowers/fruit are more discriminative
  for species ID than leaves or bark, based on botanical ID practice.
  Final answer = argmax of fused distribution, final confidence = its probability.
"""

import torch
import torch.nn.functional as F
from PIL import Image

from model import get_transforms

CONFIDENCE_THRESHOLD = 0.70  # below this, ask for a second organ photo

ORGAN_RELIABILITY = {
    "flower": 1.0,
    "fruit": 0.95,
    "leaf": 0.75,
    "bark": 0.65,
}


def predict_single(model, image: Image.Image, label_map: dict, species_names: dict,
                    device, organ: str = "leaf"):
    """Returns (probs tensor over classes, top species_id, top confidence)."""
    transform = get_transforms(train=False)
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()

    idx_to_species = {v: k for k, v in label_map.items()}
    top_idx = int(torch.argmax(probs).item())
    top_species_id = idx_to_species[top_idx]
    top_conf = float(probs[top_idx].item())

    return probs, top_species_id, top_conf


def format_result(probs, label_map, species_names, top_k=3):
    idx_to_species = {v: k for k, v in label_map.items()}
    top_vals, top_idxs = torch.topk(probs, min(top_k, len(probs)))
    results = []
    for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
        sid = idx_to_species[idx]
        results.append({
            "species_id": sid,
            "species_name": species_names.get(sid, sid),
            "confidence": round(val, 4),
        })
    return results


def fuse_predictions(probs_a: torch.Tensor, organ_a: str,
                      probs_b: torch.Tensor, organ_b: str) -> torch.Tensor:
    """Confidence + reliability weighted fusion of two organ predictions."""
    conf_a = float(torch.max(probs_a).item())
    conf_b = float(torch.max(probs_b).item())

    weight_a = conf_a * ORGAN_RELIABILITY.get(organ_a, 0.7)
    weight_b = conf_b * ORGAN_RELIABILITY.get(organ_b, 0.7)

    total = weight_a + weight_b
    if total == 0:
        return (probs_a + probs_b) / 2

    fused = (probs_a * weight_a + probs_b * weight_b) / total
    return fused


def is_confident(confidence: float) -> bool:
    return confidence >= CONFIDENCE_THRESHOLD
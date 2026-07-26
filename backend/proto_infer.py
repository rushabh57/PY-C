"""
proto_infer.py
--------------
Nearest-prototype inference + organ-aware fusion, following the
MediOrg-XFusionNet principle (Rathod et al.): an organ's contribution to
the final decision should reflect both its RELEVANCE (how well it
matches a candidate species) and its RELIABILITY (how trustworthy that
match is), combined multiplicatively -- not a plain average, and not
fixed per-organ weights.

Simplified from the full paper (no MC-dropout/evidential heads -- this
is a frozen-backbone, prototype-matching setup), but keeps the same
shape: relevance a_o comes from per-organ similarity, reliability r_o is
a confidence-derived proxy, and beta_o = normalize(a_o * r_o).
"""

import torch
import torch.nn.functional as F
from PIL import Image

from model import get_transforms

CONFIDENCE_THRESHOLD = 0.60  # below this, treat the prediction as unreliable
RELIABILITY_LAMBDA = 3.0     # higher = harsher penalty on low-confidence organs


def load_prototypes(path):
    data = torch.load(path, map_location="cpu")
    return data["prototypes"], data["species_names"]


def embed_image(backbone, image: Image.Image):
    transform = get_transforms(train=False)
    x = transform(image.convert("RGB")).unsqueeze(0)
    return backbone.embed(x).squeeze(0).cpu()


def _species_similarities(query_emb, prototypes, organ=None):
    species_ids = {sid for sid, _organ in prototypes.keys()}
    sims = {}
    for sid in species_ids:
        key = (sid, organ) if organ and (sid, organ) in prototypes else (sid, "all")
        proto = prototypes[key]
        sims[sid] = F.cosine_similarity(query_emb.unsqueeze(0), proto.unsqueeze(0)).item()
    return sims


def predict_single(backbone, image, prototypes, species_names, organ="leaf", temperature=10.0):
    query_emb = embed_image(backbone, image)
    sims = _species_similarities(query_emb, prototypes, organ)
    return _rank(sims, species_names, temperature)


def fuse_predictions(backbone, image_a, organ_a, image_b, organ_b, prototypes,
                      species_names, temperature=10.0):
    """MediOrg-style relevance x reliability fusion.

    a_o (relevance)  = softmax-normalized similarity to the winning species per organ
    r_o (reliability) = exp(-lambda * (1 - top_similarity_o)), so an organ that's
                         confidently unsure about ANY species (low peak similarity)
                         gets down-weighted, even if it happens to favor this species
    beta_o            = normalize(a_o * r_o)  -- an organ must be both relevant
                         AND reliable to swing the fused decision
    """
    emb_a = embed_image(backbone, image_a)
    emb_b = embed_image(backbone, image_b)

    sims_a = _species_similarities(emb_a, prototypes, organ_a)
    sims_b = _species_similarities(emb_b, prototypes, organ_b)

    top_sim_a = max(sims_a.values())
    top_sim_b = max(sims_b.values())

    reliability_a = torch.exp(torch.tensor(-RELIABILITY_LAMBDA * (1 - top_sim_a))).item()
    reliability_b = torch.exp(torch.tensor(-RELIABILITY_LAMBDA * (1 - top_sim_b))).item()

    total_reliability = reliability_a + reliability_b
    beta_a = reliability_a / total_reliability
    beta_b = reliability_b / total_reliability

    fused_sims = {
        sid: beta_a * sims_a[sid] + beta_b * sims_b[sid]
        for sid in sims_a
    }

    result = _rank(fused_sims, species_names, temperature)
    fusion_weights = {"photo_a": round(beta_a, 4), "photo_b": round(beta_b, 4)}
    return result, sims_a, sims_b, fusion_weights


def _rank(sims: dict, species_names: dict, temperature: float):
    ids = list(sims.keys())
    scores = torch.tensor([sims[sid] for sid in ids])
    probs = F.softmax(scores * temperature, dim=0)

    ranked = sorted(zip(ids, probs.tolist()), key=lambda x: -x[1])
    top_id, top_conf = ranked[0]

    top_k = [
        {"species_id": sid, "species_name": species_names.get(sid, sid), "confidence": round(conf, 4)}
        for sid, conf in ranked[:3]
    ]
    return top_id, top_conf, top_k


def is_confident(confidence: float) -> bool:
    return confidence >= CONFIDENCE_THRESHOLD
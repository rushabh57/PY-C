"""
proto_infer.py
--------------
Prototype-based (nearest-neighbor) inference + organ-aware fusion.
Replaces infer_utils.py's softmax classifier + confidence-weighted fusion.
No ORGAN_RELIABILITY constants -- organ fusion is similarity averaging
across each organ's own prototype, with graceful fallback to the
organ-agnostic "all" prototype when a species has no prototype for that
specific organ yet.
"""

import torch
import torch.nn.functional as F
from PIL import Image

from model import get_transforms

CONFIDENCE_THRESHOLD = 0.60  # cosine-sim-derived confidence, different scale than softmax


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
    emb_a = embed_image(backbone, image_a)
    emb_b = embed_image(backbone, image_b)

    sims_a = _species_similarities(emb_a, prototypes, organ_a)
    sims_b = _species_similarities(emb_b, prototypes, organ_b)

    fused_sims = {sid: (sims_a[sid] + sims_b[sid]) / 2 for sid in sims_a}
    return _rank(fused_sims, species_names, temperature), sims_a, sims_b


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
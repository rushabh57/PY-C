# """
# app.py
# ------
# FastAPI inference server for medicinal plant identification
# (prototype-based, MediOrg-style relevance x reliability fusion).

# Run: uvicorn app:app --reload --port 8000
# """

# import io
# import logging
# import torch
# import time

# from fastapi import FastAPI, File, Form, HTTPException, UploadFile
# from fastapi.middleware.cors import CORSMiddleware
# from PIL import Image

# from model import build_embedding_backbone
# from proto_infer import fuse_predictions, is_confident, load_prototypes, predict_single
# import pandas as pd

# PROTOTYPES_PATH = "prototypes.pt"
# logging.basicConfig(
#     level=logging.INFO,
#     format="[%(asctime)s] %(message)s",
#     datefmt="%H:%M:%S",
# )
# logger = logging.getLogger("plant-id")

# app = FastAPI(title="Medicinal Plant Identifier (few-shot, multi-organ fusion)")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# backbone = None
# prototypes = {}
# species_names = {}


# @app.on_event("startup")
# def load_model():
#     global backbone, prototypes, species_names
#     logger.info("loading embedding backbone...")
#     # print("[APP] loading embedding backbone...")
#     backbone = build_embedding_backbone(device)
#     prototypes, species_names = load_prototypes(PROTOTYPES_PATH)
#     logger.info(f"loaded {len(prototypes)} prototype vectors, {len(species_names)} medicinal species: "
#                 f"{sorted(species_names.values())}")
#     # print(f"[APP] loaded {len(prototypes)} prototype vectors, {len(species_names)} medicinal species")


# def _load_image(upload: UploadFile) -> Image.Image:
#     try:
#         return Image.open(io.BytesIO(upload.file.read()))
#     except Exception:
#         raise HTTPException(400, "Could not read image file")


# @app.get("/health")
# def health():
#     return {"status": "ok", "num_species": len(species_names), "species": sorted(species_names.values())}


# @app.post("/predict")
# def predict(image: UploadFile = File(...), organ: str = Form("leaf")):
#     if backbone is None:
#         raise HTTPException(503, "Model not loaded")

#     t0 = time.time()
#     img = _load_image(image)
#     top_species_id, top_conf, top_k = predict_single(backbone, img, prototypes, species_names, organ)
#     elapsed_ms = (time.time() - t0) * 1000

#     conf_flag = is_confident(top_conf)
#     top_k_str = ", ".join(f"{c['species_name']}={c['confidence']:.3f}" for c in top_k)

#     logger.info(
#         f"/predict  organ={organ:<8} "
#         f"-> {species_names.get(top_species_id, top_species_id):<15} "
#         f"conf={top_conf:.4f} ({'CONFIDENT' if conf_flag else 'low-confidence'})  "
#         f"top3=[{top_k_str}]  {elapsed_ms:.0f}ms"
#     )

#     return {
#         "top_species_id": top_species_id,
#         "top_species_name": species_names.get(top_species_id, top_species_id),
#         "confidence": round(top_conf, 4),
#         "confident": is_confident(top_conf),
#         "top_k": top_k,
#         "organ": organ,
#     }


# @app.post("/predict-fusion")
# def predict_fusion(
#     image_a: UploadFile = File(...),
#     organ_a: str = Form(...),
#     image_b: UploadFile = File(...),
#     organ_b: str = Form(...),
# ):
#     if backbone is None:
#         raise HTTPException(503, "Model not loaded")

#     t0 = time.time()
#     img_a = _load_image(image_a)
#     img_b = _load_image(image_b)

#     (top_species_id, top_conf, top_k), sims_a, sims_b, fusion_weights = fuse_predictions(
#         backbone, img_a, organ_a, img_b, organ_b, prototypes, species_names
#     )
#     elapsed_ms = (time.time() - t0) * 1000
#     conf_flag = is_confident(top_conf)
#     top_k_str = ", ".join(f"{c['species_name']}={c['confidence']:.3f}" for c in top_k)

#     logger.info(
#         f"/predict-fusion  photo_a=[{organ_a}, conf={sims_a[top_species_id]:.3f}, "
#         f"weight={fusion_weights['photo_a']:.3f}]  "
#         f"photo_b=[{organ_b}, conf={sims_b[top_species_id]:.3f}, "
#         f"weight={fusion_weights['photo_b']:.3f}]  "
#         f"-> {species_names.get(top_species_id, top_species_id):<15} "
#         f"fused_conf={top_conf:.4f} ({'CONFIDENT' if conf_flag else 'low-confidence'})  "
#         f"top3=[{top_k_str}]  {elapsed_ms:.0f}ms"
#     )
    
#     return {
#         "top_species_id": top_species_id,
#         "top_species_name": species_names.get(top_species_id, top_species_id),
#         "confidence": round(top_conf, 4),
#         "confident": is_confident(top_conf),
#         "top_k": top_k,
#         "individual": {
#             "photo_a": {"organ": organ_a, "confidence": round(sims_a[top_species_id], 4),
#                         "fusion_weight": fusion_weights["photo_a"]},
#             "photo_b": {"organ": organ_b, "confidence": round(sims_b[top_species_id], 4),
#                         "fusion_weight": fusion_weights["photo_b"]},
#         },
#     }

"""
app.py
------
FastAPI inference server for medicinal plant identification
(prototype-based, MediOrg-style relevance x reliability fusion).

Run: uvicorn app:app --reload --port 8000
"""

import io
import logging
import time

import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model import build_embedding_backbone
from proto_infer import fuse_predictions, is_confident, load_prototypes, predict_single

PROTOTYPES_PATH = "prototypes.pt"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("plant-id")

app = FastAPI(title="Medicinal Plant Identifier (few-shot, multi-organ fusion)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backbone = None
prototypes = {}
species_names = {}


@app.on_event("startup")
def load_model():
    global backbone, prototypes, species_names
    logger.info("loading embedding backbone...")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(PROTOTYPES_PATH)
    logger.info(f"loaded {len(prototypes)} prototype vectors, {len(species_names)} medicinal species: "
                f"{sorted(species_names.values())}")


def _load_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(io.BytesIO(upload.file.read()))
    except Exception:
        raise HTTPException(400, "Could not read image file")


@app.get("/health")
def health():
    return {"status": "ok", "num_species": len(species_names), "species": sorted(species_names.values())}


@app.post("/predict")
def predict(image: UploadFile = File(...), organ: str = Form("leaf")):
    if backbone is None:
        raise HTTPException(503, "Model not loaded")

    t0 = time.time()
    img = _load_image(image)
    top_species_id, top_conf, top_k = predict_single(backbone, img, prototypes, species_names, organ)
    elapsed_ms = (time.time() - t0) * 1000

    conf_flag = is_confident(top_conf)

    logger.info(
        f"/predict  organ={organ}  -> {species_names.get(top_species_id, top_species_id)}  "
        f"conf={top_conf:.4f} ({'CONFIDENT' if conf_flag else 'low-confidence'})  {elapsed_ms:.0f}ms"
    )
    table_df = pd.DataFrame(top_k)[["species_name", "confidence"]]
    table_df.columns = ["Species", "Confidence"]
    print(table_df.to_markdown(index=False, floatfmt=".4f"))
    print()

    return {
        "top_species_id": top_species_id,
        "top_species_name": species_names.get(top_species_id, top_species_id),
        "confidence": round(top_conf, 4),
        "confident": conf_flag,
        "top_k": top_k,
        "organ": organ,
    }


@app.post("/predict-fusion")
def predict_fusion(
    image_a: UploadFile = File(...),
    organ_a: str = Form(...),
    image_b: UploadFile = File(...),
    organ_b: str = Form(...),
):
    if backbone is None:
        raise HTTPException(503, "Model not loaded")

    t0 = time.time()
    img_a = _load_image(image_a)
    img_b = _load_image(image_b)

    (top_species_id, top_conf, top_k), sims_a, sims_b, fusion_weights = fuse_predictions(
        backbone, img_a, organ_a, img_b, organ_b, prototypes, species_names
    )
    elapsed_ms = (time.time() - t0) * 1000
    conf_flag = is_confident(top_conf)

    logger.info(
        f"/predict-fusion  -> {species_names.get(top_species_id, top_species_id)}  "
        f"fused_conf={top_conf:.4f} ({'CONFIDENT' if conf_flag else 'low-confidence'})  {elapsed_ms:.0f}ms"
    )

    organs_df = pd.DataFrame([
        {"Photo": "photo_a", "Organ": organ_a, "Confidence": sims_a[top_species_id],
         "Fusion Weight": fusion_weights["photo_a"]},
        {"Photo": "photo_b", "Organ": organ_b, "Confidence": sims_b[top_species_id],
         "Fusion Weight": fusion_weights["photo_b"]},
    ])
    print(organs_df.to_markdown(index=False, floatfmt=".4f"))
    print()

    top_k_df = pd.DataFrame(top_k)[["species_name", "confidence"]]
    top_k_df.columns = ["Species", "Fused Confidence"]
    print(top_k_df.to_markdown(index=False, floatfmt=".4f"))
    print()

    return {
        "top_species_id": top_species_id,
        "top_species_name": species_names.get(top_species_id, top_species_id),
        "confidence": round(top_conf, 4),
        "confident": conf_flag,
        "top_k": top_k,
        "individual": {
            "photo_a": {"organ": organ_a, "confidence": round(sims_a[top_species_id], 4),
                        "fusion_weight": fusion_weights["photo_a"]},
            "photo_b": {"organ": organ_b, "confidence": round(sims_b[top_species_id], 4),
                        "fusion_weight": fusion_weights["photo_b"]},
        },
    }
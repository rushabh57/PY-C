# """
# app.py
# ------
# FastAPI inference server.

# Run: uvicorn app:app --reload --port 8000

# Endpoints:
#   POST /predict          multipart: image, organ  -> single-organ prediction
#   POST /predict-fusion    multipart: image_a, organ_a, image_b, organ_b -> fused prediction
#   GET  /health
# """

# import io
# import json

# import torch
# from fastapi import FastAPI, File, Form, UploadFile, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from PIL import Image

# from model import build_model
# from infer_utils import predict_single, format_result, fuse_predictions, is_confident

# CHECKPOINT_PATH = "checkpoint.pt"
# LABELS_PATH = "checkpoint.pt.labels.json"

# app = FastAPI(title="Plant Species Identifier")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # tighten in prod
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = None
# label_map = {}
# species_names = {}


# @app.on_event("startup")
# def load_model():
#     global model, label_map, species_names
#     with open(LABELS_PATH) as f:
#         meta = json.load(f)
#     label_map = meta["label_map"]
#     species_names = meta["species_names"]

#     m = build_model(num_classes=len(label_map), pretrained=False)
#     ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
#     m.load_state_dict(ckpt["model_state"])
#     m.to(device)
#     m.eval()
#     model = m
#     print(f"[APP] model loaded, {len(label_map)} species")


# def _load_image(upload: UploadFile) -> Image.Image:
#     try:
#         return Image.open(io.BytesIO(upload.file.read()))
#     except Exception:
#         raise HTTPException(400, "Could not read image file")


# @app.get("/health")
# def health():
#     return {"status": "ok", "num_classes": len(label_map)}


# @app.post("/predict")
# def predict(image: UploadFile = File(...), organ: str = Form("leaf")):
#     if model is None:
#         raise HTTPException(503, "Model not loaded")

#     img = _load_image(image)
#     probs, top_species_id, top_conf = predict_single(
#         model, img, label_map, species_names, device, organ
#     )

#     return {
#         "top_species_id": top_species_id,
#         "top_species_name": species_names.get(top_species_id, top_species_id),
#         "confidence": round(top_conf, 4),
#         "confident": is_confident(top_conf),
#         "top_k": format_result(probs, label_map, species_names, top_k=3),
#         "organ": organ,
#     }


# @app.post("/predict-fusion")
# def predict_fusion(
#     image_a: UploadFile = File(...),
#     organ_a: str = Form(...),
#     image_b: UploadFile = File(...),
#     organ_b: str = Form(...),
# ):
#     if model is None:
#         raise HTTPException(503, "Model not loaded")

#     img_a = _load_image(image_a)
#     img_b = _load_image(image_b)

#     probs_a, _, conf_a = predict_single(model, img_a, label_map, species_names, device, organ_a)
#     probs_b, _, conf_b = predict_single(model, img_b, label_map, species_names, device, organ_b)

#     fused = fuse_predictions(probs_a, organ_a, probs_b, organ_b)
#     top_idx = int(torch.argmax(fused).item())
#     idx_to_species = {v: k for k, v in label_map.items()}
#     top_species_id = idx_to_species[top_idx]
#     top_conf = float(fused[top_idx].item())

#     return {
#         "top_species_id": top_species_id,
#         "top_species_name": species_names.get(top_species_id, top_species_id),
#         "confidence": round(top_conf, 4),
#         "confident": is_confident(top_conf),
#         "top_k": format_result(fused, label_map, species_names, top_k=3),
#        "individual": {
#             "photo_a": {"organ": organ_a, "confidence": round(conf_a, 4)},
#             "photo_b": {"organ": organ_b, "confidence": round(conf_b, 4)},
#         },
#     }

"""
app.py
------
FastAPI inference server -- prototype-based (few-shot) version.

Run: uvicorn app:app --reload --port 8000
"""

import io

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model import build_embedding_backbone
from proto_infer import fuse_predictions, is_confident, load_prototypes, predict_single

PROTOTYPES_PATH = "prototypes.pt"

app = FastAPI(title="Plant Species Identifier (few-shot)")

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
    print("[APP] loading embedding backbone...")
    backbone = build_embedding_backbone(device)
    prototypes, species_names = load_prototypes(PROTOTYPES_PATH)
    print(f"[APP] loaded {len(prototypes)} prototype vectors, {len(species_names)} species")


def _load_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(io.BytesIO(upload.file.read()))
    except Exception:
        raise HTTPException(400, "Could not read image file")


@app.get("/health")
def health():
    return {"status": "ok", "num_species": len(species_names)}


@app.post("/predict")
def predict(image: UploadFile = File(...), organ: str = Form("leaf")):
    if backbone is None:
        raise HTTPException(503, "Model not loaded")

    img = _load_image(image)
    top_species_id, top_conf, top_k = predict_single(backbone, img, prototypes, species_names, organ)

    return {
        "top_species_id": top_species_id,
        "top_species_name": species_names.get(top_species_id, top_species_id),
        "confidence": round(top_conf, 4),
        "confident": is_confident(top_conf),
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

    img_a = _load_image(image_a)
    img_b = _load_image(image_b)

    (top_species_id, top_conf, top_k), sims_a, sims_b = fuse_predictions(
        backbone, img_a, organ_a, img_b, organ_b, prototypes, species_names
    )

    return {
        "top_species_id": top_species_id,
        "top_species_name": species_names.get(top_species_id, top_species_id),
        "confidence": round(top_conf, 4),
        "confident": is_confident(top_conf),
        "top_k": top_k,
        "individual": {
            "photo_a": {"organ": organ_a, "confidence": round(sims_a[top_species_id], 4)},
            "photo_b": {"organ": organ_b, "confidence": round(sims_b[top_species_id], 4)},
        },
    }
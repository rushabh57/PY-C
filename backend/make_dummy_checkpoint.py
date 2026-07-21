"""
make_dummy_checkpoint.py
-------------------------
Generates a placeholder checkpoint so you can boot app.py and test the
upload -> inference -> response pipeline before real training is done.
Predictions will be meaningless (random head), but confidence scores,
the 0.70 threshold branching, and fusion math all run for real.

Run once: python make_dummy_checkpoint.py
"""

import json
import torch
from model import build_model

DUMMY_SPECIES = {
    "sp001": "Mango (Mangifera indica)",
    "sp002": "Neem (Azadirachta indica)",
    "sp003": "Banyan (Ficus benghalensis)",
    "sp004": "Hibiscus (Hibiscus rosa-sinensis)",
    "sp005": "Rose (Rosa indica)",
}

label_map = {sid: i for i, sid in enumerate(DUMMY_SPECIES.keys())}

model = build_model(num_classes=len(label_map), pretrained=True)  # real ImageNet backbone, random head

torch.save({
    "model_state": model.state_dict(),
    "label_map": label_map,
    "species_names": DUMMY_SPECIES,
}, "checkpoint.pt")

with open("checkpoint.pt.labels.json", "w") as f:
    json.dump({"label_map": label_map, "species_names": DUMMY_SPECIES}, f, indent=2)

print("[OK] wrote checkpoint.pt + checkpoint.pt.labels.json (placeholder, untrained head)")
# Plant Species Identifier — Multi-Organ Fusion

## Flow
1. Upload leaf (or any organ) → `/predict`
2. `confidence >= 0.70` → done, show answer
3. `confidence < 0.70` → frontend shows second upload slot ("upload trunk/flower/fruit")
4. Second image uploaded → `/predict-fusion` runs both images through the model,
   combined via confidence × organ-reliability weighted average
5. Final answer shown with per-organ confidence breakdown

## Dataset
Use **PlantNet-300K** — it already has organ-labeled photos (leaf/flower/fruit/bark) per species, which is exactly what fusion needs.
- Site: https://plantnet.org/en/2021/03/30/a-plntnet-dataset-for-machine-learning-plantnet-300k/
- Direct download (Zenodo): search "PlantNet-300K Zenodo" — file is ~30GB, includes
  `images/`, `plantnet300K_metadata.json`, `plantnet300K_species_id_2_name.json`
- I couldn't download it for you — my sandbox only reaches package registries (pypi/npm/github), not Zenodo.

Smaller alternative for a quick prototype (leaf-only, no fusion): **Flavia leaf dataset** (~1900 images, 32 species).

### Prep
```bash
cd backend
pip install -r requirements.txt
python prepare_plantnet.py --root ./plantnet_300K --out metadata.csv
```
This produces `metadata.csv` with columns `filename, species_id, species_name, organ, split` — what `dataset.py` reads.

## Train
```bash
python train.py --csv metadata.csv --images ./plantnet_300K --epochs 15 --batch_size 32
```
Produces `checkpoint.pt` + `checkpoint.pt.labels.json`.
Phase 1 (3 epochs default) trains only the classifier head — fast, good for sanity-checking your pipeline before committing to a full fine-tune. Phase 2 unfreezes the backbone.

GPU strongly recommended (300K images). CPU works but is slow — fine if you first prototype on a 5–10 species subset of the CSV.

## Serve
```bash
uvicorn app:app --reload --port 8000
```
`checkpoint.pt` and `checkpoint.pt.labels.json` must sit in `backend/` next to `app.py`.

## Frontend
Drop `PlantIdentifier.jsx` into your existing Vite + shadcn/ui React app (matches your OJT Portal stack).
Set `VITE_API_BASE` in `.env` if the backend isn't on `localhost:8000`.

```bash
npm install  # shadcn/ui Card + Button assumed already set up
```

## Fusion weights
Static organ reliability priors in `infer_utils.py`:
```python
ORGAN_RELIABILITY = {"flower": 1.0, "fruit": 0.95, "leaf": 0.75, "bark": 0.65}
```
Tune these against your own val-set accuracy per organ once trained — botanically flowers/fruit are more species-discriminative than leaves, but your actual per-organ accuracy numbers should win over the prior.
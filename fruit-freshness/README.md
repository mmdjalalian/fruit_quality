# 🍎🍊 Fruit Ripeness Classifier

Upload a photo of an apple or an orange and the model predicts whether it's
**ripe**, **unripe**, or **rotten** — with a confidence percentage for each
class. Built on a fine-tuned **EfficientNet-B0** (PyTorch), exported to
**ONNX** for fast CPU inference, and served via **FastAPI** and/or
**Streamlit**.

![Example output](docs/example_output.png)
*(Mockup of the app UI and API response shape — replace with a real
screenshot once you've trained on your own dataset.)*

---

## How it works

```
data/ (your images)
    │
    ▼
src/train.py  ──►  models/efficientnet_b0_fruit.pt   (PyTorch checkpoint)
    │
    ▼
src/export_onnx.py  ──►  models/efficientnet_b0_fruit.onnx + labels.json
    │
    ▼
api/main.py (FastAPI)  or  app_streamlit.py (Streamlit)  ──►  serves predictions
```

Training uses PyTorch + torchvision's pretrained `EfficientNet_B0_Weights`.
Deployment only needs **ONNX Runtime** (no torch required in the
container), which keeps the served image small and inference fast on CPU.

---

## Project structure

```
fruit-freshness/
├── data/
│   ├── train/{ripe,unripe,rotten}/   ← put your training images here
│   └── val/{ripe,unripe,rotten}/     ← put your validation images here
├── models/                           ← trained checkpoints land here
├── src/
│   ├── config.py        # class names, image size, hyperparameters, paths
│   ├── dataset.py        # ImageFolder loading + augmentation pipeline
│   ├── model.py           # EfficientNet-B0 builder (freeze/unfreeze helpers)
│   ├── train.py            # two-stage fine-tuning loop
│   ├── export_onnx.py       # PyTorch -> ONNX export
│   └── inference.py          # shared ONNX Runtime inference class
├── api/
│   └── main.py           # FastAPI app (/health, /predict)
├── app_streamlit.py      # Streamlit UI
├── requirements.txt      # full dev/training environment
├── requirements-api.txt  # lean deployment environment (no torch)
├── Dockerfile             # serves FastAPI
├── Dockerfile.streamlit   # serves Streamlit (e.g. for HF Spaces)
└── docs/example_output.png
```

---

## 1. Collect a dataset

You need photos of apples and oranges in three states: **ripe**, **unripe**,
**rotten**. Good free sources:

- **Kaggle** — search datasets like "fruits fresh and rotten classification"
  (e.g. `kaggle datasets download -d sriramr/fruits-fresh-and-rotten-for-classification`)
  and remap their categories into `ripe` / `unripe` / `rotten`.
- **Google Images** — for `unripe` specifically (most public rotten/fresh
  datasets don't include an unripe class), you'll likely need to
  supplement with manual downloads or a browser extension bulk-downloader.

Aim for **at least 150–300 images per class** to get something reasonable
out of transfer learning; more is better. Drop images (mixing apples and
oranges freely — this model classifies ripeness state only, not fruit
type) into:

```
data/train/ripe/      data/val/ripe/
data/train/unripe/    data/val/unripe/
data/train/rotten/    data/val/rotten/
```

A common split is 80% train / 20% val. Any `.jpg`/`.png`/`.webp` works —
resizing happens automatically in the pipeline (step 2).

> Want the model to also tell apples from oranges? Rename the folders to
> `apple_ripe`, `orange_ripe`, etc., set `CLASS_NAMES` in `src/config.py`
> to match, and everything else works unchanged.

---

## 2. Setup

```bash
git clone <this-repo>
cd fruit-freshness
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

Resizing to 224×224 and augmentation (random flips, rotation, color
jitter, small affine shifts) are already wired up in `src/dataset.py` — no
separate preprocessing script needed, it runs live in the training
dataloader.

---

## 3. Train

```bash
cd src
python train.py --epochs-head 5 --epochs-finetune 15 --batch-size 32
```

This runs two stages:
1. **Head-only training** — the pretrained EfficientNet-B0 backbone is
   frozen; only the new 3-class classifier head trains (fast, stabilizes
   before touching the backbone).
2. **Full fine-tuning** — the whole network unfreezes and trains at a
   lower learning rate.

The best checkpoint (by validation accuracy) is saved to
`models/efficientnet_b0_fruit.pt`, and class labels to
`models/labels.json`. Runs fine on CPU for a small dataset; a GPU will
speed it up significantly for larger ones.

---

## 4. Export to ONNX

```bash
python export_onnx.py
```

Produces `models/efficientnet_b0_fruit.onnx`. This is what the API and
Streamlit app actually load at inference time — ONNX Runtime on CPU is
significantly faster than PyTorch eager-mode for single-image inference,
with no GPU required.

---

## 5. Run the API (FastAPI)

```bash
# from the project root
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- Interactive docs: `http://localhost:8000/docs`
- Health check: `GET /health`
- Prediction: `POST /predict` (multipart form, field name `file`)

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/apple.jpg"
```

Response:

```json
{
  "filename": "apple.jpg",
  "prediction": "ripe",
  "confidence_percent": 91.4,
  "probabilities_percent": {
    "ripe": 91.4,
    "unripe": 5.1,
    "rotten": 3.5
  }
}
```

---

## 6. Run the web app (Streamlit)

```bash
streamlit run app_streamlit.py
```

Opens at `http://localhost:8501` — drag and drop an image, get the
prediction and a probability breakdown with progress bars.

---

## 7. Containerize with Docker

**FastAPI image** (lean — ONNX Runtime only, no PyTorch):

```bash
docker build -t fruit-api -f Dockerfile .
docker run -p 8000:8000 fruit-api
```

**Streamlit image**:

```bash
docker build -t fruit-app -f Dockerfile.streamlit .
docker run -p 8501:8501 fruit-app
```

Both images expect `models/efficientnet_b0_fruit.onnx` and
`models/labels.json` to already exist (i.e. train + export locally
first, then build — the Dockerfile copies `models/` in).

---

## 8. Deploy

### Hugging Face Spaces (free)
1. Create a new Space → SDK: **Docker**.
2. Push this repo (rename `Dockerfile.streamlit` to `Dockerfile` for a
   Streamlit Space, or keep `Dockerfile` as-is for an API-only Space with
   a `/docs` page).
3. Make sure `models/efficientnet_b0_fruit.onnx` and `models/labels.json`
   are committed (use [Git LFS](https://git-lfs.github.com/) if the ONNX
   file is large) — Spaces builds only what's in the repo, it doesn't run
   your training step.
4. Space builds automatically and serves on port 7860 by default — update
   `EXPOSE`/`CMD` port in the Dockerfile to `7860` for HF Spaces
   specifically, or set `app_port: 7860` in the Space's README metadata.

### Render
1. New **Web Service** → connect this repo → Environment: **Docker**.
2. Render auto-detects `Dockerfile`. Set the port to `8000` (or whatever
   you exposed) in the service settings.
3. Same note as above: commit the trained ONNX model to the repo (or fetch
   it from cloud storage at container startup) since Render doesn't run
   your training script.

---

## Notes & tips

- **Class order matters.** `torchvision.datasets.ImageFolder` assigns
  labels alphabetically from folder names. `src/config.py`'s
  `CLASS_NAMES = ["ripe", "rotten", "unripe"]` is already in that
  alphabetical order — if you rename folders, update this list to match
  the new alphabetical order too, and re-run training.
- **Why EfficientNet-B0?** ~4M trainable head + ~5.3M backbone params,
  224×224 input — the lightest model in the EfficientNet family, which
  keeps training fast and CPU inference practical without sacrificing much
  accuracy versus larger variants (B3/B7).
- **Why export to ONNX instead of serving PyTorch directly?** ONNX Runtime
  avoids shipping the full PyTorch/CUDA stack in your deployment image,
  starts faster, and is noticeably quicker for single-image CPU inference
  — which matters on free-tier hosting (HF Spaces/Render) with limited
  CPU.
- **Improving accuracy:** more data per class (especially `unripe`, which
  is the hardest to source), stronger augmentation for underrepresented
  classes, and increasing `EPOCHS_FINE_TUNE` in `src/config.py` are the
  first levers to pull.

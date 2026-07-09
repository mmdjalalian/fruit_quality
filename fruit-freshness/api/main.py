"""
FastAPI service for the fruit-ripeness classifier.

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Docs:
    http://localhost:8000/docs
"""

import io
import sys
import os

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Make src/ importable regardless of the working directory this is launched from.
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from inference import FruitRipenessClassifier  # noqa: E402

app = FastAPI(
    title="Fruit Ripeness Classifier API",
    description="Upload a photo of an apple or orange and get back its ripeness state: ripe, unripe, or rotten.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = None  # lazy-loaded so the API can boot even before a model exists


@app.on_event("startup")
def load_model():
    global classifier
    try:
        classifier = FruitRipenessClassifier()
        print("Model loaded successfully.")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("The API will start, but /predict will return 503 until a model is exported.")


@app.get("/")
def root():
    return {
        "message": "Fruit Ripeness Classifier API",
        "endpoints": {"health": "/health", "predict": "/predict (POST, multipart image)"},
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": classifier is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train and export the model first (see README).",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    result = classifier.predict(image)
    return {
        "filename": file.filename,
        "prediction": result["prediction"],
        "confidence_percent": result["confidence"],
        "probabilities_percent": result["probabilities"],
    }

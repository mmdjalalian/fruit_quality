"""
Shared ONNX Runtime inference logic used by both the FastAPI service
and the Streamlit app, so predictions stay identical across both.
"""

import json
import os

import numpy as np
from PIL import Image

from config import CLASS_NAMES, IMG_SIZE, MEAN, STD, ONNX_PATH, LABELS_PATH


class FruitRipenessClassifier:
    def __init__(self, onnx_path: str = ONNX_PATH, labels_path: str = LABELS_PATH):
        import onnxruntime as ort  # imported here so the module can be inspected without the dep

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path}. Run train.py then export_onnx.py first."
            )

        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        if os.path.exists(labels_path):
            with open(labels_path) as f:
                self.classes = json.load(f)
        else:
            self.classes = CLASS_NAMES

    def preprocess(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(image).astype(np.float32) / 255.0
        arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        arr = np.expand_dims(arr, axis=0)  # add batch dim
        return arr

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        exps = np.exp(logits - np.max(logits))
        return exps / exps.sum()

    def predict(self, image: Image.Image) -> dict:
        input_tensor = self.preprocess(image)
        logits = self.session.run(None, {self.input_name: input_tensor})[0][0]
        probs = self.softmax(logits)

        result = {
            "prediction": self.classes[int(np.argmax(probs))],
            "confidence": round(float(np.max(probs)) * 100, 2),
            "probabilities": {
                cls: round(float(p) * 100, 2) for cls, p in zip(self.classes, probs)
            },
        }
        return result

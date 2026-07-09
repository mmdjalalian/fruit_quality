"""
Export the fine-tuned PyTorch checkpoint to ONNX for fast CPU inference.

Usage:
    cd src
    python export_onnx.py
"""

import json
import os

import torch

from config import (
    CLASS_NAMES, IMG_SIZE, PYTORCH_CKPT, ONNX_PATH, LABELS_PATH, MODELS_DIR,
)
from model import build_model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(PYTORCH_CKPT):
        raise FileNotFoundError(
            f"No checkpoint found at {PYTORCH_CKPT}. Run train.py first."
        )

    classes = CLASS_NAMES
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f:
            classes = json.load(f)

    device = torch.device("cpu")
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(torch.load(PYTORCH_CKPT, map_location=device))
    model.eval()

    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,  # use the stable TorchScript-based exporter (avoids onnxscript dependency)
    )

    with open(LABELS_PATH, "w") as f:
        json.dump(classes, f)

    print(f"ONNX model saved to: {ONNX_PATH}")
    print(f"Labels saved to: {LABELS_PATH}")

    # Quick sanity check: run the exported model and confirm it loads + runs.
    try:
        import onnxruntime as ort
        import numpy as np

        session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        outputs = session.run(None, {"input": dummy_input.numpy().astype(np.float32)})
        print(f"Sanity check OK -- output shape: {outputs[0].shape}")
    except ImportError:
        print("onnxruntime not installed, skipping sanity check.")


if __name__ == "__main__":
    main()

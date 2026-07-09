"""
Shared configuration for the fruit-ripeness classifier.
Keep this in sync across training, export, and inference so class
ordering never drifts between the three.
"""

import os

# ---- Classes -----------------------------------------------------------
# Folder names under data/train/<class_name> and data/val/<class_name>
# must match these exactly (alphabetical order = label index order,
# since torchvision.datasets.ImageFolder sorts class names).
CLASS_NAMES = ["ripe", "rotten", "unripe"]  # alphabetical, matches ImageFolder
NUM_CLASSES = len(CLASS_NAMES)

# ---- Image / model ------------------------------------------------------
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]  # ImageNet stats (EfficientNet was pretrained on this)
STD = [0.229, 0.224, 0.225]

# ---- Training -------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS_HEAD = 5        # epochs training only the new classifier head
EPOCHS_FINE_TUNE = 15  # epochs fine-tuning the whole backbone
LR_HEAD = 1e-3
LR_FINE_TUNE = 1e-4
WEIGHT_DECAY = 1e-4

# ---- Paths ----------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
PYTORCH_CKPT = os.path.join(MODELS_DIR, "efficientnet_b0_fruit.pt")
ONNX_PATH = os.path.join(MODELS_DIR, "efficientnet_b0_fruit.onnx")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")

"""
EfficientNet-B0 model builder.

EfficientNet-B0 is chosen because it's the lightest model in the
EfficientNet family (~5.3M params, ~224x224 input) while still hitting
strong ImageNet accuracy -- a good fit for a CPU-served demo app.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from config import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    # Replace the classifier head (in_features=1280 for B0) with one
    # sized for our number of classes.
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the classifier head (stage 1 training)."""
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze the whole network for fine-tuning (stage 2 training)."""
    for param in model.parameters():
        param.requires_grad = True


if __name__ == "__main__":
    m = build_model()
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    print("Output shape:", out.shape)  # expect [2, 3]

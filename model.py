"""model.py — fixed infrastructure.

Model construction for the SMILES-2026 zero-order ResNet task.  This file is
kept equivalent to the starter infrastructure and should not be modified during
submission grading.
"""

from __future__ import annotations

import torch.nn as nn
import torchvision.models as models

from head_init import init_last_layer

_NUM_CLASSES = 100


def get_model_imagenet_head() -> nn.Module:
    """Return ResNet18 with pretrained ImageNet weights and original head."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()
    return model


def get_model() -> nn.Module:
    """Return ResNet18 with pretrained ImageNet backbone and CIFAR100 head."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    new_head = nn.Linear(in_features, _NUM_CLASSES)
    init_last_layer(new_head)
    model.fc = new_head
    model.eval()
    return model

"""Robot and edge inference at the outputs of torchvision ResNet-50 stages."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models.resnet import ResNet


# Single 224 x 224 image. SPk is the output of layerk.
FEATURE_SHAPES = {
    1: (1, 256, 56, 56),
    2: (1, 512, 28, 28),
    3: (1, 1024, 14, 14),
    4: (1, 2048, 7, 7),
}


def split_resnet50(model: ResNet, split: int) -> tuple[nn.Sequential, nn.Sequential]:
    """Share the original weights and preserve the flatten before the classifier."""
    if split not in FEATURE_SHAPES:
        raise ValueError(f"unknown ResNet-50 split {split}")
    stages = [model.layer1, model.layer2, model.layer3, model.layer4]
    head = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, *stages[:split])
    tail = nn.Sequential(*stages[split:], model.avgpool, nn.Flatten(1), model.fc)
    return head.eval(), tail.eval()

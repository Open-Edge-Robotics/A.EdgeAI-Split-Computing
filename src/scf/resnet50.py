"""Robot and edge inference at the outputs of torchvision ResNet-50 stages."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models.resnet import ResNet

from scf.quantization import decode_features, encode_features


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


@torch.inference_mode()
def run_head(head: nn.Module, image: torch.Tensor, bits: int = 4) -> bytes:
    """Run the robot's stages on a preprocessed image and serialize their output."""
    features = head(image.to(next(head.parameters()).device))
    return encode_features(features.float().cpu().numpy(), bits)


@torch.inference_mode()
def run_tail(tail: nn.Module, packet: bytes, split: int) -> torch.Tensor:
    """Check the split shape before running the edge's stages."""
    features = decode_features(packet, expected_shape=FEATURE_SHAPES[split])
    return tail(torch.from_numpy(features).to(next(tail.parameters()).device))

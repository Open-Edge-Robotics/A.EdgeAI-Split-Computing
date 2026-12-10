"""Run local inference, send raw pixels or split at a ResNet-50 stage."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import functional as F

from scf.quantization import decode_features
from scf.registry import FEATURE_SHAPES, FRAME_SHAPE, Option
from scf.resnet50 import run_head, split_resnet50


class _ResNet50:
    def __init__(self, device, net=None):
        self.device = torch.device(device)
        weights = ResNet50_Weights.IMAGENET1K_V2
        self.net = (net if net is not None else resnet50(weights=weights)).eval().to(device)
        self.parts = {s: split_resnet50(self.net, s) for s in FEATURE_SHAPES}
        self.transform = weights.transforms()

    def normalize(self, pixels):
        x = pixels.to(self.device).permute(2, 0, 1).float() / 255
        return F.normalize(x, self.transform.mean, self.transform.std)[None]


class RobotResNet50(_ResNet50):
    def samples(self, data, limit):
        path = Path(data)
        paths = [path] if path.is_file() else sorted(
            p for p in path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if not paths:
            raise ValueError(f"no input images in {path}")
        frames = []
        for i, file in enumerate(paths[:limit]):
            with Image.open(file) as im:
                im = F.resize(im.convert("RGB"), self.transform.resize_size, self.transform.interpolation)
                frames.append((i, None, np.array(F.center_crop(im, self.transform.crop_size))))
        return frames

    @torch.inference_mode()
    def run(self, o: Option, frame: np.ndarray, uid: int):
        if frame.shape != FRAME_SHAPE or frame.dtype != np.uint8:
            raise ValueError("expected a 224x224 RGB uint8 frame")
        start = perf_counter()
        kind = o.spec["kind"]
        packet = top5 = None
        if kind == "raw":
            packet = frame.tobytes()
        else:
            image = self.normalize(torch.from_numpy(frame))
            if kind == "local":
                top5 = self.net(image).topk(5).indices[0].tolist()
            else:
                head, _ = self.parts[o.spec["sp"]]
                packet = run_head(head, image, o.spec["bits"])
        return packet, top5, {"robot_ms": (perf_counter() - start) * 1000}


class EdgeResNet50(_ResNet50):
    def decode(self, o: Option, payload: bytes, uid: int):
        if o.spec["kind"] == "local" or len(payload) != o.payload_bytes:
            raise ValueError(f"invalid payload for {o.key}")
        if o.spec["kind"] == "raw":
            return torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(FRAME_SHAPE)
        shape = FEATURE_SHAPES[o.spec["sp"]]
        return torch.from_numpy(decode_features(payload, expected_shape=shape))

    @torch.inference_mode()
    def serve(self, o: Option, x: torch.Tensor, header: dict):
        if o.spec["kind"] == "raw":
            logits = self.net(self.normalize(x))
        else:
            _, tail = self.parts[o.spec["sp"]]
            logits = tail(x.to(self.device))
        return {"top5": logits.topk(5).indices[0].tolist()}, b""

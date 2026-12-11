"""Execution options shared by the robot, edge, simulator and PPO actor."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from scf.quantization import packet_size

HERE = Path(__file__).parent
FRAME_SHAPE = (224, 224, 3)
FEATURE_SHAPES = {
    1: (1, 256, 56, 56),
    2: (1, 512, 28, 28),
    3: (1, 1024, 14, 14),
    4: (1, 2048, 7, 7),
}
MODELS = ("resnet50", "smolvla")


@dataclass(frozen=True)
class Option:
    id: int
    key: str
    name: str
    spec: dict
    robot_ms: float
    edge_ms: float
    payload_bytes: int

    @property
    def uplink_mb(self) -> float:
        return self.payload_bytes / 1e6


@dataclass(frozen=True)
class Model:
    name: str
    options: tuple[Option, ...]
    request_hz: float
    max_robots: int

    @property
    def window_s(self) -> float:
        return max(0.25, 1 / self.request_hz)

    @property
    def signature(self) -> str:
        """Reject stale actions, packet formats or timings in actors and caches."""
        data = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def option(self, ref: int | str) -> Option:
        if isinstance(ref, str) and ref.isdigit():
            ref = int(ref)
        for option in self.options:
            if ref in (option.id, option.key, option.name):
                return option
        raise KeyError(f"{self.name}: unknown option {ref!r}")


def resnet_options():
    yield "local", "로컬 실행", {"kind": "local"}, 0
    yield "raw", "원본 전송", {"kind": "raw"}, 224 * 224 * 3
    for sp, shape in FEATURE_SHAPES.items():
        for bits in (32, 8, 4, 2):
            mode = "fp32" if bits == 32 else f"q{bits}"
            label = "FP32" if bits == 32 else f"{bits}비트"
            spec = {"kind": "fmq1", "sp": sp, "bits": bits}
            yield f"sp{sp}_{mode}", f"SP{sp} {label}", spec, packet_size(shape, bits)


def load(name: str) -> Model:
    if name not in MODELS:
        raise KeyError(name)
    profile = json.loads((HERE / "profiles" / f"{name}.json").read_text())
    if name == "resnet50":
        rows = list(resnet_options())
    else:
        rows = [(key, row["label"], {"kind": key}, row["payload_bytes"])
                for key, row in profile.items()]
    options = tuple(Option(i, key, label, spec, profile[key]["robot_ms"],
                           profile[key]["edge_ms"], size)
                    for i, (key, label, spec, size) in enumerate(rows))
    if name == "resnet50":
        return Model(name, options, request_hz=30, max_robots=10)
    return Model(name, options, request_hz=1, max_robots=6)


def split_profile(model: Model) -> Model:
    """Build the action space for a deployment that must split every frame."""
    if model.name != "resnet50":
        raise ValueError("split-only mode requires ResNet-50")
    splits = [o for o in model.options if o.spec["kind"] == "fmq1"]
    return replace(model, name="resnet50_split",
                   options=tuple(replace(o, id=i) for i, o in enumerate(splits)))

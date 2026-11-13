"""Execution options shared by the robot, edge, simulator and PPO actor."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).parent
MODELS = ("smolvla",)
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


def load(name: str) -> Model:
    if name not in MODELS:
        raise KeyError(name)
    profile = json.loads((HERE / "profiles" / f"{name}.json").read_text())
    rows = [(key, row["label"], {"kind": key}, row["payload_bytes"])
            for key, row in profile.items()]
    options = tuple(Option(i, key, label, spec, profile[key]["robot_ms"],
                           profile[key]["edge_ms"], size)
                    for i, (key, label, spec, size) in enumerate(rows))
    return Model(name, options, request_hz=1, max_robots=6)

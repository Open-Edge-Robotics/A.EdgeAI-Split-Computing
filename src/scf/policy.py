"""Shared PPO inputs and portable deterministic actor inference (NumPy only)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from scf.registry import HERE, Model

POLICIES = HERE / "policies"
OBS_VERSION = 1


def observe(model: Model, robots: int, bandwidth_mbps: float, queue_ms: float,
            latency_ms: float, previous: int) -> np.ndarray:
    """Use identical normalization and action order during training and deployment."""
    period = 1000 / model.request_hz
    bw = min(1000, max(5, bandwidth_mbps))
    obs = np.zeros(5 + len(model.options), dtype=np.float32)
    obs[:5] = (robots / model.max_robots, math.log10(bw) / 3,
               math.log10(bw / max(1, robots)) / 3, queue_ms / period, latency_ms / period)
    obs[5 + previous] = 1
    return np.clip(obs, -1, 4)


class Policy:
    """Two tanh layers and the discrete action logits from Stable-Baselines3 PPO."""

    def __init__(self, model: Model, directory: Path = POLICIES):
        path = Path(directory) / f"{model.name}.npz"
        with np.load(path, allow_pickle=False) as data:
            if data["signature"].item() != model.signature or data["version"].item() != OBS_VERSION:
                raise ValueError(f"{path}: incompatible profile or inputs, retrain the policy")
            self.seed = int(data["seed"].item())
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]
        self.name = f"{model.name}_seed{self.seed}"
        n = len(model.options)
        dims = (5 + n, 64, 64, n)
        for i, (w, b) in enumerate(self.layers):
            if (w.shape != (dims[i + 1], dims[i]) or b.shape != (dims[i + 1],)
                    or not np.isfinite(w).all() or not np.isfinite(b).all()):
                raise ValueError(f"{path}: invalid actor parameters")

    def act(self, obs: np.ndarray) -> int:
        x = obs
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return int(np.argmax(w @ x + b))

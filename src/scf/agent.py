"""Evaluate the current model's actor on a completed measurement window."""
from pathlib import Path

from scf.policy import POLICIES, Policy, observe
from scf.registry import Model


class Agent:
    def __init__(self, models: dict[str, Model], policies: Path = POLICIES):
        self.actors = {name: Policy(model, policies) for name, model in models.items()}
        self.previous_latency = {}

    def decide(self, model: Model, window: dict, override: float | None = None):
        actor = self.actors[model.name]
        bw = override or window.get("bandwidth_mbps") or 100.0
        source = "override" if override else window.get("bandwidth_source", "none")
        latency = window.get("latency_ms")
        if latency is None:
            latency = self.previous_latency.get(model.name, 0.0)
        self.previous_latency[model.name] = latency
        inputs = {"robots": window["robots"], "bandwidth_mbps": bw, "bandwidth_source": source,
                  "queue_ms": window["queued_ms"], "latency_ms": latency, "previous": window["decision"]}
        obs = observe(model, window["robots"], bw, window["queued_ms"], latency, window["decision"])
        return {"t": window["t"], "model": model.name, "option": actor.act(obs),
                "source": f"ppo:{actor.name}", "inputs": inputs}

"""Evaluate the current model's actor on a completed measurement window."""
from pathlib import Path

from scf.policy import POLICIES, Policy, observe
from scf.registry import Model, split_profile


class Agent:
    def __init__(self, models: dict[str, Model], policies: Path = POLICIES):
        self.actors = {name: Policy(model, policies) for name, model in models.items()}
        self.split = None
        if "resnet50" in models and (policies / "resnet50_split.npz").exists():
            self.split = split_profile(models["resnet50"])
            self.actors[self.split.name] = Policy(self.split, policies)
        self.previous_latency = {}

    def decide(self, model: Model, window: dict, override: float | None = None, split_only=False):
        if split_only and (model.name != "resnet50" or not self.split):
            raise ValueError("no split-only policy for this model")
        profile = self.split if split_only else model
        actor = self.actors[profile.name]
        bw = override or window.get("bandwidth_mbps") or 100.0
        source = "override" if override else window.get("bandwidth_source", "none")
        latency = window.get("latency_ms")
        if latency is None:
            latency = self.previous_latency.get(model.name, 0.0)
        self.previous_latency[model.name] = latency
        previous = model.option(window["decision"])
        # The constrained policy has its own one-hot order. Its training reset
        # starts at index zero, also used when entering from local or raw mode.
        index = next((o.id for o in profile.options if o.key == previous.key), 0)
        inputs = {"robots": window["robots"], "bandwidth_mbps": bw, "bandwidth_source": source,
                  "queue_ms": window["queued_ms"], "latency_ms": latency, "previous": previous.id}
        obs = observe(profile, window["robots"], bw, window["queued_ms"], latency, index)
        chosen = profile.option(actor.act(obs))
        return {"t": window["t"], "model": model.name, "option": model.option(chosen.key).id,
                "source": f"ppo:{actor.name}", "inputs": inputs}

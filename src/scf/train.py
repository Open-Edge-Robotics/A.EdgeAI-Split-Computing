"""Train a discrete PPO controller from a shared-link, single-worker latency model."""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from scf import registry
from scf.policy import OBS_VERSION, Policy, observe


class SplitEnv(gym.Env):
    """All robots apply one action per window. Link rate and load vary in bursts."""

    def __init__(self, model: registry.Model):
        self.model = model
        n = len(model.options)
        self.action_space = gym.spaces.Discrete(n)
        self.observation_space = gym.spaces.Box(-1, 4, (5 + n,), np.float32)
        self.period = 1000 / model.request_hz
        self.robot = np.array([o.robot_ms for o in model.options])
        self.edge = np.array([o.edge_ms for o in model.options])
        self.kbits = np.array([o.payload_bytes * 0.008 for o in model.options])
        # Preference costs in milliseconds, not measurements of accuracy.
        self.penalty = np.array([4.0 if o.key == "prefix4" else
                                 {2: 4.0, 4: 1.0, 8: 0.1}.get(o.spec.get("bits"), 0.0)
                                 for o in model.options])

    def _observe(self):
        return observe(self.model, self.robots, self.bw, self.queue, self.latency, self.previous)

    def _network(self):
        self.robots = int(self.np_random.integers(1, self.model.max_robots + 1))
        self.bw = 10 ** self.np_random.uniform(0.7, 3.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._network()
        self.queue = self.latency = 0.0
        self.previous = self.steps = 0
        return self._observe(), {}

    def costs(self):
        # Concurrent senders share the uplink. The worker drains its outstanding
        # queue while packets arrive, then serves this group in FIFO order.
        arrival = self.robot + self.kbits * self.robots / self.bw
        latency = np.where(self.kbits > 0,
                           np.maximum(arrival, self.queue) + self.edge * (self.robots + 1) / 2,
                           self.robot)
        cost = latency + self.penalty
        cost[self.previous] -= 0.01 * self.period
        return latency, cost

    def step(self, action):
        latency, cost = self.costs()
        self.latency = float(latency[action])
        reward = float(np.log(cost.min() / cost[action]))
        self.previous = int(action)
        self.steps += 1
        if self.np_random.random() < 0.25:
            self._network()
        self.queue = (self.np_random.random() * 2 * self.period
                      if self.np_random.random() < 0.2 else 0.0)
        return self._observe(), reward, False, self.steps >= 64, {"latency_ms": self.latency}


def export(controller, model, out, seed, samples):
    """Export the actor only, and check its decisions against the training library."""
    actor = controller.policy
    layers = [actor.mlp_extractor.policy_net[0], actor.mlp_extractor.policy_net[2], actor.action_net]
    params = {}
    for i, layer in enumerate(layers):
        params[f"w{i}"] = layer.weight.detach().cpu().numpy()
        params[f"b{i}"] = layer.bias.detach().cpu().numpy()
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{model.name}.npz"
    np.savez(path, version=OBS_VERSION, signature=model.signature, seed=seed, **params)
    policy = Policy(model, out)
    expected, _ = controller.predict(np.stack(samples), deterministic=True)
    np.testing.assert_array_equal([policy.act(x) for x in samples], expected)
    print(f"Exported {path}, verified {len(samples)} decisions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=registry.MODELS, default="resnet50")
    p.add_argument("--split-only", action="store_true", help="train on the 16 ResNet feature options")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=65536)
    p.add_argument("--out", type=Path, default=Path("runs/policies"))
    a = p.parse_args()
    torch.set_num_threads(1)
    model = registry.load(a.model)
    if a.split_only:
        model = registry.split_profile(model)
    env = SplitEnv(model)
    check_env(env)
    controller = PPO("MlpPolicy", env, seed=a.seed, device="cpu", gamma=0.90, n_steps=1024,
                     batch_size=128, n_epochs=6, learning_rate=0.001,
                     policy_kwargs={"net_arch": [64, 64], "activation_fn": torch.nn.Tanh})
    controller.learn(total_timesteps=a.steps)
    obs, _ = env.reset(seed=a.seed + 1)
    samples = []
    for _ in range(256):
        samples.append(obs)
        action, _ = controller.predict(obs, deterministic=True)
        obs, _, _, done, _ = env.step(action.item())
        if done:
            obs, _ = env.reset()
    export(controller, model, a.out, a.seed, samples)


if __name__ == "__main__":
    main()

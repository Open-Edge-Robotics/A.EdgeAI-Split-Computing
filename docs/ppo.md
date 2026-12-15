# Training and deploying PPO

Training uses Stable-Baselines3. The edge runs deterministic inference from exported NumPy arrays. A separate agent process is unnecessary. The packaged actors were trained with seed 0 for 65,536 steps each, using Stable-Baselines3 2.8.0 and Gymnasium 1.2.3.

## Reproduce the actors

From the repository root, install the training dependencies and export actors to a separate directory.

```bash
python -m pip install -e ".[runtime,train]"
python -m scf.train --model resnet50 --out runs/policies
python -m scf.train --model resnet50 --split-only --out runs/policies
python -m scf.train --model smolvla --out runs/policies
python -m scf.edge_server --policies runs/policies --split-only
```

Each export checks 256 deterministic decisions against the trained policy. Deployment needs the file for each enabled model. The split-only control also needs `resnet50_split.npz`. Keep the standard `resnet50.npz` alongside it to allow switching between modes.

## What the agent optimizes

One action applies to all connected robots. The [simulator](../src/scf/train.py) samples a changing shared uplink (about 5–1,000 Mbps), group size (1–10 for ResNet-50, 1–6 for SmolVLA) and an outstanding queue delay. The [observation](../src/scf/policy.py) includes group size, total and per-robot bandwidth, queue time, previous mean latency and a one-hot encoding of the previous action.

For N robots and B Mbps of aggregate bandwidth, the simulator estimates the arrival and average completion times in milliseconds.

```text
arrival = robot_ms + payload_bytes × 0.008 × N / B
offload_ms = max(arrival, queue_ms) + edge_ms × (N + 1) / 2
local_ms = robot_ms
```

This approximates one synchronized batch with equal uplink shares and one FIFO worker. The simulator adds preference costs of 0.1, 1 and 4 ms for 8-, 4- and 2-bit ResNet features and 4 ms for the 4-bit SmolVLA prefix. These are tunable assumptions. The previous action gets a discount of 1% of the nominal frame period. Reward is the log of the minimum candidate cost divided by the selected cost. The simulation has no measured classification accuracy or task-success term. Check prediction quality separately for your workload.

## Profiles and constraints

- The included [ResNet-50 timings](../src/scf/profiles/resnet50.json) are CPU medians from one machine. The head used one thread and the tail used four. Sizes come from the FMQ1 packet layout. CPU results need separate validation on the deployment devices.
- The [SmolVLA profile](../src/scf/profiles/smolvla.json) uses earlier two-camera measurements on AGX Orin and RTX 4090. Packet size estimates can vary with language length and tensor framing. The included clipping ranges apply to the SmolVLA image embeddings only.
- The unrestricted ResNet actor can prefer local inference or raw RGB transfer throughout a run. To evaluate dynamic splits, the separately trained split-only actor chooses among the 16 intermediate transfers. It translates actions by key so the robot always receives the normal registry ID.

To benchmark a different ResNet-50 setup, start with an editable install. Collect a profile on each side and take the corresponding `robot_ms` and `edge_ms` fields if the devices differ.

```bash
python -m scf.profile --device cpu --robot-threads 1 --edge-threads 4 --repeats 11 > profile.json
```

The profiler uses a seeded synthetic RGB frame and two warm-up iterations. Review the output before replacing `src/scf/profiles/resnet50.json`. Re-run both ResNet training commands and rebuild replay caches after changing timings or action order. Both endpoints require matching profiles. The loader checks the profile signature and input version before using an actor.

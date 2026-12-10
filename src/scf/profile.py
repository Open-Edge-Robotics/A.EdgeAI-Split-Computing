"""Benchmark the actual split paths on a repeatable synthetic input."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50

from scf.registry import FRAME_SHAPE, Option, resnet_options
from scf.options.resnet50 import EdgeResNet50, RobotResNet50


def measure(device, robot_threads, edge_threads, repeats):
    frame = np.random.default_rng(0).integers(0, 256, FRAME_SHAPE, dtype=np.uint8)
    net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
    robot, edge = RobotResNet50(device, net), EdgeResNet50(device, net)
    timings = {}
    packets = {}
    torch.set_num_threads(robot_threads)
    for i, (key, label, spec, size) in enumerate(resnet_options()):
        o = Option(i, key, label, spec, 0, 0, size)
        times = []
        for _ in range(repeats + 2):
            blob, _, info = robot.run(o, frame, 0)
            times.append(info["robot_ms"])
        assert len(blob or b"") == size
        packets[key] = o, blob
        timings[key] = {"robot_ms": round(median(times[2:]), 3), "edge_ms": 0.0}

    torch.set_num_threads(edge_threads)
    for key, (o, blob) in packets.items():
        if blob is None:
            continue
        times = []
        for _ in range(repeats + 2):
            start = perf_counter()
            edge.serve(o, edge.decode(o, blob, 0), {})
            times.append(1000 * (perf_counter() - start))
        timings[key]["edge_ms"] = round(median(times[2:]), 3)
    return timings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--robot-threads", type=int, default=1)
    p.add_argument("--edge-threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=11)
    a = p.parse_args()
    print(json.dumps(measure(a.device, a.robot_threads, a.edge_threads, a.repeats), indent=2))


if __name__ == "__main__":
    main()

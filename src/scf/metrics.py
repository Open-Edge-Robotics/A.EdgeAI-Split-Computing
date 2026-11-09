"""Live shared-uplink estimates and latency windows for split execution."""
import collections
import threading
import time


class Bandwidth:
    """Shared-uplink estimate from timed probes."""

    def __init__(self):
        self.samples: collections.deque = collections.deque(maxlen=3)
        self.t_last = 0.0
        self.source = "none"

    def add(self, mbps: float, source: str):
        if mbps > 0:
            self.samples.append(mbps)
            self.t_last, self.source = time.monotonic(), source

    @property
    def mbps(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None

    def snapshot(self) -> dict:
        age = time.monotonic() - self.t_last if self.samples else None
        return {"mbps": round(self.mbps, 1) if self.samples else None, "source": self.source,
                "age_s": round(age, 2) if age is not None else None, "samples": [round(v, 1) for v in self.samples]}


class Metrics:
    """Measurement windows of what the decision agent needs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset_window()
        self.service = collections.defaultdict(lambda: 2.0)  # EWMA GPU ms per (model, option): queue estimate
        self.edge_ms = {}                                     # EWMA decode + GPU ms per (model, option)
        self.window: dict = {}

    def reset_window(self):
        self.uplink_bytes, self.requests, self.probe_bytes = 0, 0, 0
        self.latency, self.wait, self.gpu = [], [], []

    def on_request(self, nbytes: int):
        with self.lock:
            self.uplink_bytes += nbytes
            self.requests += 1

    def on_served(self, key: tuple, wait_ms: float, decode_ms: float, gpu_ms: float):
        with self.lock:
            self.wait.append(wait_ms)
            self.gpu.append(gpu_ms)
            self.service[key] = 0.8 * self.service[key] + 0.2 * gpu_ms
            e = decode_ms + gpu_ms
            self.edge_ms[key] = e if key not in self.edge_ms else 0.8 * self.edge_ms[key] + 0.2 * e

    def on_report(self, latencies: list[float]):
        with self.lock:
            self.latency.extend(latencies)

    def roll(self, window_s: float, bw: Bandwidth, **extra) -> dict:
        with self.lock:
            w = {
                "t": time.time(), "window_s": window_s, **extra,
                "uplink_mbps": self.uplink_bytes * 8 / 1e6 / window_s,
                "requests": self.requests,
                "latency_ms": sum(self.latency) / len(self.latency) if self.latency else None,
                "frames": len(self.latency),
                "wait_ms": sum(self.wait) / len(self.wait) if self.wait else 0.0,
                "gpu_ms": sum(self.gpu) / len(self.gpu) if self.gpu else None,
                "bandwidth_mbps": bw.mbps, "bandwidth_source": bw.source,
                "probe_bytes": self.probe_bytes,
            }
            self.reset_window()
            self.window = w
            return w

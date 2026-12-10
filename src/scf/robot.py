"""Robot runtime (real or virtual), for every model the edge may run (--models).

Real: loads each model's runtime the first time the edge asks for that model, prepares its test inputs once
(ResNet-50: test images decoded into uint8 224x224 frames; SmolVLA: LIBERO observations from
runs/cache/smolvla_frames.npz), runs the current option on each frame (everything before the split), sends the
payload and waits for the result. Virtual: no model; waits the profile's robot time, then sends a real payload
from a cache made once on the robot (``--make-cache``), so the edge does the real decode and GPU work and the
Wi-Fi carries real bytes.

Frames are paced at --fps (default: the model's request rate, 30 Hz ResNet-50, 1 Hz SmolVLA). Latest-frame-only:
while a frame is in flight the robot does not queue new ones, missed ticks are counted as drops (the simulator's
no-backlog setting). Every measurement window the robot reports its frame latencies to the edge (agent input).
The robot answers bandwidth probes and, on a model switch, reconnects with the new model.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import queue
import socket
import threading
import time
from pathlib import Path

from scf import registry, wire
from scf.cache import read_cache, write_cache

DEFAULT_DATA = {"resnet50": None, "smolvla": "runs/cache/smolvla_frames.npz"}


def make_cache(model_name: str, data: str | None, out: Path, limit: int, device: str):
    from scf.options import robot_runtime

    model = registry.load(model_name)
    robot = robot_runtime(model, device)
    samples = robot.samples(data or DEFAULT_DATA[model_name], limit)
    write_cache(out, model, robot, samples)
    print(f"cached {len(samples)} frames for {model.name} in {out}")


def check(result: dict, label) -> str:
    """Per-frame correctness when there is a label (ResNet-50 top-1); empty otherwise."""
    if "top5" in result and label is not None:
        return str(int(result["top5"][0] == label))
    return ""



class Robot:
    def __init__(self, a):
        self.a = a
        self.names = a.models.split(",")
        self.virtual = a.virtual
        self.models = {name: registry.load(name) for name in self.names}
        self.runtimes, self.inputs, self.caches = {}, {}, {}
        self.send_lock = threading.Lock()   # one writer at a time on the socket (frames, reports, probe replies)
        self.state_lock = threading.Lock()  # the current decision; never held while sending
        self.sock: socket.socket | None = None
        self.ros = None  # (udp socket, address) of the ROS 2 bridge, scf.ros_bridge
        if a.ros_udp:
            host, port = a.ros_udp.rsplit(":", 1)
            self.ros = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))

    def _to_ros(self, model: str, n: int, o, latency: float, result: dict, body: bytes, local_top5):
        rec = {"robot": self.a.robot, "model": model, "frame": n, "option": o.id, "latency_ms": round(latency, 2)}
        top5 = result.get("top5") or local_top5
        if top5:
            rec["top1"] = top5[0]
        if result.get("action_shape") and body:
            rec["action_shape"] = result["action_shape"]
            rec["action"] = [round(v, 5) for v in struct.unpack(f"<{len(body) // 4}f", body)]
        try:
            self.ros[0].sendto(json.dumps(rec).encode(), self.ros[1])
        except OSError:
            pass  # the bridge is optional; a missing listener must not stop the robot

    # ---- per model state, loaded on first use ----------------------------------------------------
    def _prepare(self, name: str):
        if name in self.runtimes or name in self.caches:
            return
        a = self.a
        if self.virtual:
            path = Path(self.a.cache.format(model=name))
            self.caches[name] = read_cache(path, self.models[name])
        else:
            from scf.options import robot_runtime
            rt = robot_runtime(self.models[name], a.device)
            data = a.data if name == "resnet50" else a.frames
            self.inputs[name] = rt.samples(data or DEFAULT_DATA[name], a.limit)
            self.runtimes[name] = rt

    def _send(self, header: dict, body: bytes = b""):
        with self.send_lock:
            return wire.send(self.sock, header, body)

    def _receive(self, results: queue.Queue, state: dict):
        try:
            while state["alive"]:
                h, body = wire.receive(self.sock)
                kind = h["type"]
                if kind == "result":
                    results.put((h, body, time.monotonic()))
                elif kind == "decision":
                    with self.state_lock:
                        state["decision"] = {"epoch": h["epoch"], "option": h["option"]}
                elif kind == "probe":
                    self._send({"type": "probe_ack", "id": h["id"]}, bytes(int(h["bytes"])))
                elif kind == "switch":
                    state["switch"] = h["model"]
        except (EOFError, OSError, wire.WireError):
            pass
        state["alive"] = False
        results.put((None, b"", time.monotonic()))

    def _frame(self, model: registry.Model, d: dict, n: int):
        o = model.option(d["option"])
        if self.virtual:
            entries = self.caches[model.name][o.id]
            uid, label, payload, out_local = entries[n % len(entries)]
            time.sleep(o.robot_ms / 1e3)
            return o, uid, label, payload, out_local, o.robot_ms
        uid, label, x = self.inputs[model.name][n % len(self.inputs[model.name])]
        payload, out_local, t = self.runtimes[model.name].run(o, x, uid)
        return o, uid, label, payload, out_local, t["robot_ms"]

    # ---- one connection: hello, frames until the end, a switch, or the edge going away -------------
    def session(self, deadline: float, writer) -> str | None:
        a = self.a
        self.sock = socket.create_connection((a.host, a.port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._send({"type": "hello", "robot": a.robot, "models": self.names, "model": self.names[0],
                    "virtual": self.virtual, "gflops": a.gflops})
        h, _ = wire.receive(self.sock)
        if h["type"] != "welcome":
            self.sock.close()
            if h.get("retry"):
                return "retry"
            raise SystemExit(f"edge refused: {h}")
        model = self.models[h["model"]]
        if h.get("signature") != model.signature:
            self.sock.close()
            raise ValueError("robot and edge execution profiles do not match")
        self._prepare(model.name)
        state = {"alive": True, "switch": None,
                 "decision": {"epoch": h["decision"]["epoch"], "option": h["decision"]["option"]}}
        results: queue.Queue = queue.Queue()
        threading.Thread(target=self._receive, args=(results, state), daemon=True).start()
        period = 1.0 / (a.fps or model.request_hz)
        report = a.report or model.window_s
        start = next_tick = time.monotonic()
        last_report, pending, drops, n = start, [], 0, 0
        print(f"robot {a.robot}: {model.name}, {'virtual' if self.virtual else 'real'}, {1 / period:g} Hz", flush=True)
        while state["alive"] and time.monotonic() < deadline:
            with self.state_lock:
                d = dict(state["decision"])
            t0 = time.monotonic()
            o, uid, label, payload, out_local, robot_ms = self._frame(model, d, n)
            result, r, body = "", {}, b""
            if payload is None:
                latency = (time.monotonic() - t0) * 1e3
                result = check({"top5": out_local}, label) if out_local else ""
            else:
                try:
                    self._send({"type": "infer", "frame": n, "uid": uid, "option": o.id, "epoch": d["epoch"],
                                "robot_ms": robot_ms}, payload)
                except OSError:
                    break
                r, body, t_r = results.get(timeout=a.timeout)
                if r is None:
                    break
                if r.get("error"):
                    raise RuntimeError(f"edge rejected frame {n}: {r['error']}")
                latency = (t_r - t0) * 1e3
                result = check(r, label)
            if self.ros:
                self._to_ros(model.name, n, o, latency, r, body, out_local)
            pending.append(round(latency, 3))
            writer.writerow([f"{time.time():.6f}", model.name, n, uid, o.id, d["epoch"], f"{robot_ms:.3f}",
                             len(payload) if payload else 0, f"{latency:.3f}", result, drops])
            n += 1
            next_tick += period
            now = time.monotonic()
            if now > next_tick:  # latest-frame-only: skip the ticks we missed
                missed = int((now - next_tick) / period) + 1
                drops += missed
                next_tick += missed * period
            if now - last_report >= report:
                try:
                    self._send({"type": "report", "latency_ms": pending, "drops": drops, "option": o.id,
                                "epoch": d["epoch"]})
                except OSError:
                    break
                pending, last_report = [], now
            time.sleep(max(0.0, min(next_tick, deadline) - time.monotonic()))
        switched = state["switch"]
        state["alive"] = False
        try:
            if not switched:
                self._send({"type": "bye"})
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        print(f"robot {a.robot}: {model.name} {n} frames, {drops} dropped"
              + (f", switching to {switched}" if switched else ""), flush=True)
        return switched

    def run(self):
        a = self.a
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / f"robot_{a.robot}.csv", "w", newline="")
        w = csv.writer(log)
        w.writerow(["t", "model", "frame", "uid", "option", "epoch", "robot_ms", "bytes", "latency_ms", "result", "drops"])
        for name in self.names:  # load every model up front, so a model switch costs only the reconnect
            self._prepare(name)
        deadline = time.monotonic() + a.duration if a.duration else float("inf")
        try:
            while time.monotonic() < deadline:
                try:
                    nxt = self.session(deadline, w)
                except (ConnectionRefusedError, ConnectionResetError, EOFError):
                    nxt = "retry" if a.reconnect else None
                log.flush()
                if nxt is None:
                    break
                if nxt != "retry" and nxt not in self.names:
                    print(f"robot {a.robot}: edge switched to {nxt}, not in {self.names}; stopping", flush=True)
                    break
                time.sleep(0.5)
        finally:
            if self.sock:
                self.sock.close()
            if self.ros:
                self.ros[0].close()
            log.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", "--model", default="resnet50", help="models this robot can run (comma list)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5300)
    p.add_argument("--robot", default="r0")
    p.add_argument("--virtual", action="store_true")
    p.add_argument("--cache", default="runs/cache/payloads_{model}.zip", help="virtual payload cache ({model})")
    p.add_argument("--make-cache", action="store_true", help="build the cache of the first --models model")
    p.add_argument("--data", default=None, help="image file or folder for ResNet-50")
    p.add_argument("--frames", default=None, help="SmolVLA observations (npz)")
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fps", type=float, default=0.0, help="request rate; 0 = the model's rate")
    p.add_argument("--duration", type=float, default=0.0, help="seconds; 0 runs until stopped")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--gflops", type=float, default=1000.0, help="robot compute (sim units), sent in hello")
    p.add_argument("--report", type=float, default=0.0, help="latency report interval (s); 0 = edge window")
    p.add_argument("--reconnect", action="store_true", help="keep retrying when the edge is not up (operation)")
    p.add_argument("--ros-udp", default="", help="host:port of scf.ros_bridge; every result is sent there as JSON")
    p.add_argument("--out", default="runs/robots")
    a = p.parse_args(argv)
    if a.fps < 0 or a.duration < 0 or a.limit < 1 or a.timeout <= 0:
        p.error("invalid frame rate, duration, limit or timeout")
    if not a.robot.isidentifier():
        p.error("--robot must be an identifier, e.g. r1")
    if "resnet50" in a.models.split(",") and (a.make_cache or not a.virtual) and not a.data:
        p.error("--data is required to run the ResNet-50 head")
    if a.make_cache:
        name = a.models.split(",")[0]
        data = a.data if name == "resnet50" else a.frames
        make_cache(name, data, Path(str(a.cache).format(model=name)), a.limit or 16, a.device)
        return
    Robot(a).run()


if __name__ == "__main__":
    main()

"""Run robot sessions with supplied model runtimes or replay a validated packet cache."""
from __future__ import annotations

import csv
import queue
import socket
import threading
import time
from pathlib import Path

from scf import registry, wire
from scf.cache import read_cache

def check(result: dict, label) -> str:
    """Per-frame correctness when there is a label (ResNet-50 top-1); empty otherwise."""
    if "top5" in result and label is not None:
        return str(int(result["top5"][0] == label))
    return ""


class Robot:
    def __init__(self, a, models: dict[str, registry.Model], robot_runtime):
        self.a = a
        self.names = list(models)
        self.virtual = a.virtual
        self.models = models
        self.robot_runtime = robot_runtime
        self.runtimes, self.inputs, self.caches = {}, {}, {}
        self.send_lock = threading.Lock()   # one writer at a time on the socket (frames, reports, probe replies)
        self.state_lock = threading.Lock()  # the current decision; never held while sending
        self.sock: socket.socket | None = None

    # ---- per model state, loaded on first use ----------------------------------------------------
    def _prepare(self, name: str):
        if name in self.runtimes or name in self.caches:
            return
        a = self.a
        if self.virtual:
            path = Path(self.a.cache.format(model=name))
            self.caches[name] = read_cache(path, self.models[name])
        else:
            rt = self.robot_runtime(self.models[name], a.device)
            self.inputs[name] = rt.samples(a.data, a.limit)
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
            log.close()

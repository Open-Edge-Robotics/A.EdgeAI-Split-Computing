"""Many robots share an inference worker and one decision per measurement window.

The integrated PPO agent uses the measured uplink unless --bandwidth-mbps
overrides its input. A fixed decision persists until PPO is re-enabled.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import math
import queue
import signal
import struct
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from scf import registry, wire
from scf.agent import Agent
from scf.metrics import Bandwidth, Metrics
from scf.policy import POLICIES

PROBE_MAX, PROBE_S, PROBE_EVERY = 2 << 20, 0.030, 2.0
PROBE_TAIL_MIN = 384 << 10  # timed part of a probe at least this big: a small transfer after idle reads low
ASSETS = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript"}
EXPORTS = ("requests.csv", "decisions.jsonl", "windows.jsonl", "agent.jsonl")


@dataclass
class Session:
    robot: str
    virtual: bool
    writer: asyncio.StreamWriter
    model: str
    gflops: float = 0.0
    connected: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    frames: int = 0
    drops: int = 0
    option: int | None = None
    epoch: int | None = None
    win_bytes: int = 0
    win_latency: list = field(default_factory=list)
    uplink_mbps: float = 0.0
    latency_ms: float | None = None


@dataclass
class Job:
    session: Session
    model: registry.Model
    runtime: object
    header: dict
    body: bytes
    wire_bytes: int
    t_recv: float
    x: object = None
    t_decoded: float = 0.0
    decode_ms: float = 0.0
    error: str | None = None


class EdgeServer:
    def __init__(self, models: list[str], out: Path, device: str = "cpu", decoders: int = 4,
                 initial: dict | None = None, policies: Path = POLICIES):
        from scf.options import edge_runtime

        self.models = {m: registry.load(m) for m in models}
        self.agent = Agent(self.models, policies)
        self.runtimes = {m: edge_runtime(self.models[m], device) for m in models}
        self.initial = {m: self.models[m].option((initial or {}).get(m, 0)).id for m in models}
        self.model = self.models[models[0]]
        self.runtime = self.runtimes[models[0]]
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, Session] = {}
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self.inflight = 0
        self.metrics = Metrics()
        self.bandwidth = Bandwidth()
        self.switching = False
        self.decision = {"epoch": 0, "model": self.model.name, "option": self.initial[self.model.name],
                         "source": "initial", "t": time.time()}
        self.control = {"mode": "ppo", "bandwidth_mbps": None}
        self.history: collections.deque = collections.deque([self.decision], maxlen=500)
        self.results: collections.deque = collections.deque(maxlen=200)
        self.windows_log: collections.deque = collections.deque(maxlen=600)
        self.subscribers: set[asyncio.Queue] = set()
        self.probe_seq, self.probe_wait, self.probe_rr = 0, {}, 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.busy_until = 0.0
        self.started = time.time()
        self._req_log = open(out / "requests.csv", "w", newline="")
        self._req_csv = csv.writer(self._req_log)
        self._req_csv.writerow(["t_recv", "robot", "virtual", "frame", "uid", "option", "epoch", "wire_bytes",
                                "wait_ms", "decode_ms", "gpu_ms", "top1", "model", "transfer_ms"])
        self._dec_log = open(out / "decisions.jsonl", "a")
        self._agent_log = open(out / "agent.jsonl", "a")
        self._win_log = open(out / "windows.jsonl", "a")
        self._dec_log.write(json.dumps(self.decision) + "\n")
        self.worker = threading.Thread(target=self._work, name="gpu-worker", daemon=True)
        # Decode concurrently before queuing inference on the shared worker.
        self.decoder = ThreadPoolExecutor(max_workers=decoders, thread_name_prefix="decode")

    # ---- events for /api/v1/stream -----------------------------------------------------------------
    def publish(self, kind: str, data: dict):
        for q in list(self.subscribers):
            if q.full():
                continue  # a slow client misses events instead of slowing the server
            q.put_nowait((kind, data))

    def publish_threadsafe(self, kind: str, data: dict):
        if self.loop and self.subscribers:
            self.loop.call_soon_threadsafe(self.publish, kind, data)

    # ---- CPU decode (parallel) then GPU worker (one request at a time, FIFO) -------------------------
    def _decode(self, job: Job):
        h = job.header
        t0 = time.monotonic()
        try:
            job.x = job.runtime.decode(job.model.option(h["option"]), job.body, h["uid"])
        except Exception as e:  # noqa: BLE001 - reported to the robot
            job.error = f"{type(e).__name__}: {e}"[:200]
        job.body = b""
        job.t_decoded = time.monotonic()
        job.decode_ms = (job.t_decoded - t0) * 1e3
        self.jobs.put(job)

    def _work(self):
        while (job := self.jobs.get()) is not None:
            h = job.header
            o = job.model.option(h["option"])
            key = (job.model.name, o.id)
            t0 = time.monotonic()
            self.busy_until = t0 + self.metrics.service[key] / 1e3
            fields, body, gpu_ms = {}, b"", 0.0
            if job.error is None:
                try:
                    fields, body = job.runtime.serve(o, job.x, h)
                except Exception as e:  # noqa: BLE001
                    job.error = f"{type(e).__name__}: {e}"[:200]
                gpu_ms = (time.monotonic() - t0) * 1e3
            job.x = None
            wait_ms = (t0 - job.t_decoded) * 1e3
            reply = {"type": "result", "frame": h["frame"], "wait_ms": wait_ms, "decode_ms": job.decode_ms,
                     "gpu_ms": gpu_ms, "queue_len": self.jobs.qsize(), **fields}
            if job.error:
                reply["error"] = job.error
            self.metrics.on_served(key, wait_ms, job.decode_ms, gpu_ms)
            out = fields.get("top5", [-1])[0] if "top5" in fields else ""
            self._req_csv.writerow([f"{job.t_recv:.6f}", job.session.robot, int(job.session.virtual), h["frame"],
                                    h["uid"], o.id, h.get("epoch"), job.wire_bytes, f"{wait_ms:.3f}",
                                    f"{job.decode_ms:.3f}", f"{gpu_ms:.3f}", out, job.model.name,
                                    f"{h.get('_transfer_ms', 0):.3f}"])
            res = {"t": time.time(), "robot": job.session.robot, "model": job.model.name, "frame": h["frame"],
                   "option": o.id, "wait_ms": round(wait_ms, 2), "decode_ms": round(job.decode_ms, 2),
                   "gpu_ms": round(gpu_ms, 2), "error": job.error}
            if "top5" in fields:
                res["top1"] = fields["top5"][0]
            elif body:
                n = min(len(body) // 4, 7)
                res["action0"] = [round(v, 4) for v in struct.unpack(f"<{n}f", body[: 4 * n])]
            self.results.append(res)
            self.publish_threadsafe("result", res)
            self.busy_until = 0.0
            self.inflight -= 1
            asyncio.run_coroutine_threadsafe(self._send(job.session, reply, body), self.loop)

    def queued_ms(self) -> float:
        with self.jobs.mutex:
            pending = list(self.jobs.queue)
        backlog = sum(self.metrics.service[(j.model.name, j.header["option"])] for j in pending if j)
        return backlog + max(0.0, (self.busy_until - time.monotonic()) * 1e3)

    # ---- network ---------------------------------------------------------------------------
    async def _send(self, s: Session, header: dict, body: bytes = b""):
        try:
            await wire.write(s.writer, header, body)
        except (ConnectionError, RuntimeError):
            pass

    async def handle_robot(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        s = None
        try:
            h, _, _ = await wire.read(reader)
            offered = h.get("models") or [h.get("model")]
            if h["type"] != "hello":
                return
            if self.switching:
                await wire.write(writer, {"type": "error", "error": "switching", "retry": True})
                return
            if self.model.name not in offered:
                await wire.write(writer, {"type": "error", "error": f"edge runs {self.model.name}, robot offers {offered}"})
                return
            if not isinstance(h.get("robot"), str) or not h["robot"].isidentifier():
                await wire.write(writer, {"type": "error", "error": "invalid robot identifier"})
                return
            s = Session(h["robot"], bool(h.get("virtual")), writer, self.model.name, float(h.get("gflops", 0.0)))
            old = self.sessions.get(s.robot)
            if old is not None:
                old.writer.close()
            self.sessions[s.robot] = s
            await wire.write(writer, {"type": "welcome", "model": self.model.name, "decision": self.decision,
                                      "signature": self.model.signature})
            while True:
                h, body, nbytes, t_first, t_mid = await wire.read_timed(reader)
                t_last = time.monotonic()
                timed = len(body) - wire.TIMED_HEAD
                if h["type"] == "infer":  # probes are timed on their own below
                    self.metrics.on_transfer(nbytes, t_first, t_mid, t_last, timed)
                s.last_seen = t_last
                kind = h["type"]
                if kind == "infer":
                    if s.model != self.model.name or self.switching:
                        continue  # a frame of the old model after a switch
                    if (type(h.get("option")) is not int or not 0 <= h["option"] < len(self.model.options)
                            or type(h.get("uid")) is not int or type(h.get("frame")) is not int):
                        raise wire.WireError("invalid inference request")
                    self.metrics.on_request(nbytes)
                    s.win_bytes += nbytes
                    s.option, s.epoch = h["option"], h.get("epoch")
                    h["_transfer_ms"] = (t_last - t_mid) * 1e3 if t_mid else 0.0
                    self.inflight += 1
                    self.decoder.submit(self._decode, Job(s, self.model, self.runtime, h, body, nbytes, t_last))
                elif kind == "report":
                    lat = [float(v) for v in h.get("latency_ms", [])]
                    if not all(math.isfinite(t) and t >= 0 for t in lat):
                        raise wire.WireError("invalid latency")
                    self.metrics.on_report(lat)
                    s.win_latency.extend(lat)
                    s.frames += len(lat)
                    s.drops = int(h.get("drops", s.drops))
                    if lat and h.get("option") is not None:
                        s.option, s.epoch = self.model.option(h["option"]).id, h.get("epoch")
                elif kind == "probe_ack":
                    sent = self.probe_wait.pop(h.get("id"), None)
                    with self.metrics.lock:
                        self.metrics.probe_bytes += nbytes
                    if sent is not None and t_mid is not None and t_last > t_mid:
                        self.bandwidth.add(timed * 8 / 1e6 / (t_last - t_mid), "probe")
                elif kind == "bye":
                    break
        except (asyncio.IncompleteReadError, ConnectionError, wire.WireError, ValueError, TypeError, KeyError):
            pass
        finally:
            if s is not None and self.sessions.get(s.robot) is s:
                del self.sessions[s.robot]
            writer.close()

    # ---- decisions, control, model ---------------------------------------------------------------
    async def set_decision(self, option, source: str, inputs: dict | None = None) -> dict:
        if source.startswith("ppo") and self.control["mode"] != "ppo":
            raise PermissionError(f"control mode is {self.control['mode']}, ppo decisions are not applied")
        o = self.model.option(option)
        if not source.startswith("ppo") and source != "model switch":
            self.control = {"mode": "fixed", "option": o.id}
        if o.id == self.decision["option"] and source == self.decision["source"]:
            return self.decision
        prev = self.decision["option"]
        self.decision = {"epoch": self.decision["epoch"] + 1, "model": self.model.name, "option": o.id, "prev": prev,
                         "source": source, "t": time.time()}
        if inputs:
            self.decision["inputs"] = inputs
        self._log_decision()
        msg = {"type": "decision", "epoch": self.decision["epoch"], "option": o.id}
        await asyncio.gather(*(self._send(s, msg) for s in list(self.sessions.values())))
        return self.decision

    def _log_decision(self):
        self.history.append(self.decision)
        self._dec_log.write(json.dumps(self.decision, ensure_ascii=False) + "\n")
        self._dec_log.flush()
        self.publish("decision", self.decision)

    @property
    def can_split_only(self):
        return self.model.name == "resnet50" and self.agent.split is not None

    async def set_control(self, body: dict) -> dict:
        mode = body.get("mode")
        if mode == "ppo":
            bw = body.get("bandwidth_mbps")
            if bw is not None and (type(bw) not in (float, int) or not 0 < bw < math.inf):
                raise ValueError("bandwidth_mbps must be positive or null")
            split_only = body.get("split_only", False)
            if type(split_only) is not bool:
                raise ValueError("split_only must be a boolean")
            if split_only and not self.can_split_only:
                raise ValueError("no split-only policy for this model")
            self.control = {"mode": "ppo", "bandwidth_mbps": bw, "split_only": split_only}
        elif mode == "fixed":
            o = self.model.option(body["option"])
            await self.set_decision(o.id, "fixed")
            self.control = {"mode": "fixed", "option": o.id}
        else:
            raise ValueError("mode must be ppo or fixed")
        self.publish("control", self.control)
        return self.control

    async def switch_model(self, name: str) -> dict:
        if name not in self.models:
            raise KeyError(f"model {name!r} not loaded (have {list(self.models)})")
        if name == self.model.name or self.switching:
            return {"model": self.model.name, "switching": self.switching}
        self.switching = True
        try:
            sessions = list(self.sessions.values())
            await asyncio.gather(*(self._send(s, {"type": "switch", "model": name}) for s in sessions))
            for s in sessions:
                s.writer.close()
            for _ in range(600):  # the old model's queued frames finish first
                if self.inflight <= 0 and self.jobs.empty():
                    break
                await asyncio.sleep(0.05)
            if self.inflight:
                raise RuntimeError("model switch timed out while draining requests")
            self.model, self.runtime = self.models[name], self.runtimes[name]
            self.metrics = Metrics()
            self.probe_wait.clear()
            prev = self.decision["option"]
            self.decision = {"epoch": self.decision["epoch"] + 1, "model": name, "option": self.initial[name],
                             "prev": prev, "source": "model switch", "t": time.time()}
            self._log_decision()
            if self.control["mode"] == "fixed":
                self.control = {"mode": "fixed", "option": self.initial[name]}
            elif not self.can_split_only:
                self.control["split_only"] = False
            self.publish("model", {"model": name})
        finally:
            self.switching = False
        return {"model": name, "switching": False}

    def status(self) -> dict:
        o = self.model.option(self.decision["option"])
        m = self.model.name
        return {
            "model": m, "models": list(self.models), "switching": self.switching,
            "decision": self.decision | {"name": o.name}, "control": self.control,
            "robots": [{"robot": s.robot, "virtual": s.virtual, "age_s": round(time.monotonic() - s.connected, 1),
                        "frames": s.frames, "drops": s.drops, "option": s.option, "epoch": s.epoch,
                        "latency_ms": None if s.latency_ms is None else round(s.latency_ms, 1),
                        "uplink_mbps": round(s.uplink_mbps, 2)} for s in self.sessions.values()],
            "window": self.metrics.window, "bandwidth": self.bandwidth.snapshot(),
            "queue_len": self.jobs.qsize(), "queued_ms": round(self.queued_ms(), 1),
            "service": {str(k[1]): round(v, 2) for k, v in self.metrics.edge_ms.items() if k[0] == m},
            "options": [{"id": x.id, "key": x.key, "name": x.name, "uplink_mb": x.uplink_mb, "robot_ms": x.robot_ms,
                         "edge_ms": x.edge_ms, "payload_bytes": x.payload_bytes} for x in self.model.options],
            "request_hz": self.model.request_hz, "max_robots": self.model.max_robots,
            "split_only_available": self.can_split_only, "started": self.started,
        }

    # ---- HTTP ------------------------------------------------------------------------------
    async def _route(self, method: str, path: str, query: dict, body: dict):
        n = int(query.get("n", ["50"])[0])
        if method == "GET" and path in ("/status", "/api/v1/status"):
            return self.status()
        if path in ("/decision", "/api/v1/decision"):
            if method == "POST":
                return await self.set_decision(body["option"], "http")
            return self.decision
        if path == "/api/v1/control":
            return await self.set_control(body) if method == "POST" else self.control
        if path == "/api/v1/model":
            if method == "POST":
                return await self.switch_model(body["model"])
            return {"model": self.model.name, "models": list(self.models), "switching": self.switching}
        if path == "/api/v1/history":
            return list(self.history)[-n:]
        if path == "/api/v1/results":
            return list(self.results)[-n:]
        if path == "/api/v1/windows":
            return list(self.windows_log)[-n:]
        raise FileNotFoundError(path)

    async def handle_http(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        ctype, data, code = "application/json; charset=utf-8", b"", 200
        try:
            request = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            method, target, _ = request.split("\r\n", 1)[0].split(" ", 2)
            url = urllib.parse.urlsplit(target)
            path, query = url.path.rstrip("/") or "/", urllib.parse.parse_qs(url.query)
            length = 0
            for line in request.split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1])
            if not 0 <= length <= 65536:
                raise ValueError("invalid HTTP body length")
            body = json.loads(await reader.readexactly(length)) if length else {}
            if method == "GET" and path == "/api/v1/stream":
                await self._stream(writer)
                return
            asset = "index.html" if path == "/" else path[1:]
            if method == "GET" and asset in ASSETS:
                data = (Path(__file__).parent / "ui" / asset).read_bytes()
                ctype = ASSETS[asset] + "; charset=utf-8"
            elif method == "GET" and path.startswith("/api/v1/export/"):
                name = path.rsplit("/", 1)[1]
                f = (Path(self.out) / name) if name in EXPORTS else None
                if f is None or not f.exists():
                    raise FileNotFoundError(name)
                self._req_log.flush()
                data = f.read_bytes()
                ctype = "text/csv; charset=utf-8" if name.endswith(".csv") else "application/x-ndjson"
            else:
                data = json.dumps(await self._route(method, path, query, body), ensure_ascii=False).encode()
        except FileNotFoundError as e:
            code, data = 404, json.dumps({"error": f"not found: {e}"}).encode()
        except PermissionError as e:
            code, data = 409, json.dumps({"error": str(e)}).encode()
        except Exception as e:  # noqa: BLE001
            code, data = 400, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 409: "Conflict"}[code]
        writer.write(f"HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(data)}\r\n"
                     f"Connection: close\r\n\r\n".encode() + data)
        try:
            await writer.drain()
        finally:
            writer.close()

    async def _stream(self, writer: asyncio.StreamWriter):
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self.subscribers.add(q)
        try:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         b"Connection: keep-alive\r\n\r\n")
            writer.write(f"event: status\ndata: {json.dumps(self.status(), ensure_ascii=False)}\n\n".encode())
            await writer.drain()
            while True:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=15)
                    writer.write(f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
                except asyncio.TimeoutError:
                    writer.write(b": keepalive\n\n")
                await writer.drain()
        except (ConnectionError, RuntimeError):
            pass
        finally:
            self.subscribers.discard(q)
            writer.close()

    # ---- periodic work -----------------------------------------------------------------------
    async def windows(self):
        while True:
            model = self.model
            ws = model.window_s
            await asyncio.sleep(ws)
            if self.switching or self.model != model:
                continue
            for s in list(self.sessions.values()):
                s.uplink_mbps = s.win_bytes * 8 / 1e6 / ws
                if s.win_latency:
                    s.latency_ms = sum(s.win_latency) / len(s.win_latency)
                s.win_bytes, s.win_latency = 0, []
            w = self.metrics.roll(ws, self.bandwidth, model=self.model.name, robots=len(self.sessions),
                                  virtual=sum(s.virtual for s in self.sessions.values()),
                                  queue_len=self.jobs.qsize(), queued_ms=self.queued_ms())
            w["decision"] = self.decision["option"]
            self.windows_log.append(w)
            self._win_log.write(json.dumps(w) + "\n")
            self._win_log.flush()
            self._req_log.flush()
            self.publish("window", w)
            if self.control["mode"] == "ppo" and self.sessions:
                decision = self.agent.decide(self.model, w, self.control["bandwidth_mbps"],
                                             self.control.get("split_only", False))
                self._agent_log.write(json.dumps(decision) + "\n")
                self._agent_log.flush()
                await self.set_decision(decision["option"], decision["source"], decision["inputs"])

    async def probes(self):
        while True:
            await asyncio.sleep(0.5)
            if self.switching or not self.sessions:
                continue
            fresh = self.bandwidth.samples and time.monotonic() - self.bandwidth.t_last < PROBE_EVERY
            if fresh or self.probe_wait:
                for k, t in list(self.probe_wait.items()):
                    if time.monotonic() - t > 5.0:
                        del self.probe_wait[k]  # lost (robot left)
                continue
            pool = [x for x in self.sessions.values() if not x.virtual] or list(self.sessions.values())
            s = sorted(pool, key=lambda x: x.robot)[self.probe_rr % len(pool)]  # real robots first, in turn
            self.probe_rr += 1
            est = self.bandwidth.mbps or 100.0
            size = int(min(PROBE_MAX, wire.TIMED_HEAD + max(PROBE_TAIL_MIN, est * 1e6 / 8 * PROBE_S)))
            self.probe_seq += 1
            self.probe_wait[self.probe_seq] = time.monotonic()
            await self._send(s, {"type": "probe", "id": self.probe_seq, "bytes": size})

    async def serve(self, host: str, port: int, http_port: int):
        self.loop = asyncio.get_running_loop()
        self.worker.start()
        connections = set()

        def track(handler):
            async def connected(reader, writer):
                connections.add(writer)
                try:
                    await handler(reader, writer)
                finally:
                    connections.discard(writer)
                    writer.close()
            return connected

        robots = await asyncio.start_server(track(self.handle_robot), host, port, limit=1 << 20)
        http = await asyncio.start_server(track(self.handle_http), host, http_port)
        print(f"edge: {list(self.models)} (active {self.model.name}), robots on {host}:{port}, "
              f"HTTP on {host}:{http_port}, logs {self.out}", flush=True)
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, stop.set)
        # start_server already accepts connections. Close clients first so a
        # long-lived robot or dashboard stream cannot stall wait_closed().
        tasks = [asyncio.create_task(t) for t in (self.windows(), self.probes(), stop.wait())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            robots.close()
            http.close()
            for writer in list(connections):
                writer.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(robots.wait_closed(), http.wait_closed())
            self.decoder.shutdown(wait=True)
            self.jobs.put(None)
            await asyncio.to_thread(self.worker.join)
            for f in (self._req_log, self._dec_log, self._win_log, self._agent_log):
                f.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", "--model", default="resnet50", help="comma list, the first is active at start")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5300)
    p.add_argument("--http", type=int, default=5301)
    p.add_argument("--device", default="cpu")
    p.add_argument("--initial", default="0", help="initial option of the first model (id/key/name), or "
                                                  "model=option,... for several")
    p.add_argument("--control", choices=("ppo", "fixed"), default="ppo")
    p.add_argument("--split-only", action="store_true", help="PPO selects a ResNet split and bit width")
    p.add_argument("--policies", type=Path, default=POLICIES, help="directory of exported PPO actors")
    p.add_argument("--bandwidth-mbps", type=float, help="override the agent input without changing the link")
    p.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    a = p.parse_args(argv)
    models = a.models.split(",")
    initial = dict(kv.split("=", 1) for kv in a.initial.split(",")) if "=" in a.initial else {models[0]: a.initial}
    if a.bandwidth_mbps is not None and not 0 < a.bandwidth_mbps < math.inf:
        p.error("--bandwidth-mbps must be positive")
    if a.split_only:
        if (a.control != "ppo" or models[0] != "resnet50"
                or not (a.policies / "resnet50_split.npz").exists()):
            p.error("--split-only needs the ResNet split-only actor and PPO mode")
        if a.initial == "0":
            initial["resnet50"] = "sp2_q4"
        if registry.load("resnet50").option(initial.get("resnet50", 0)).spec["kind"] != "fmq1":
            p.error("--split-only needs an initial feature option")
    server = EdgeServer(models, a.out, a.device, initial=initial, policies=a.policies)
    if a.control == "fixed":
        server.control = {"mode": "fixed", "option": server.decision["option"]}
    else:
        server.control.update(bandwidth_mbps=a.bandwidth_mbps, split_only=a.split_only)
    asyncio.run(server.serve(a.host, a.port, a.http))


if __name__ == "__main__":
    main()

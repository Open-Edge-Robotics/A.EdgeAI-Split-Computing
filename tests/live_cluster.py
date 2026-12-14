"""Loopback check with one image-processing robot and one replay client.

Run with: python tests/live_cluster.py image.jpg
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path


def wait_for(check, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if result := check():
                return result
        except urllib.error.URLError:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"condition not met at line {check.__code__.co_firstlineno}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=15)


def run(image):
    with socket.socket() as tcp, socket.socket() as http:
        tcp.bind(("127.0.0.1", 0))
        http.bind(("127.0.0.1", 0))
        port = str(tcp.getsockname()[1])
        api = str(http.getsockname()[1])

    def request(route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{api}/{route}", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.read()

    def status():
        return json.loads(request("api/v1/status"))

    def applied(key, mode):
        s = status()
        target = next(o["id"] for o in s["options"] if o["key"] == key)
        return (s["control"]["mode"] == mode and s["decision"]["option"] == target
                and len(s["robots"]) == 2 and all(r["option"] == target for r in s["robots"]))

    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        cache = str(Path(tmp) / "frames.zip")
        robot = [sys.executable, "-m", "scf.robot", "--out", tmp, "--port", port, "--fps", "5"]
        subprocess.run(robot + ["--data", image, "--limit", "1", "--make-cache", "--cache", cache],
                       check=True, env=env)
        server = subprocess.Popen([sys.executable, "-m", "scf.edge_server", "--port", port, "--http", api,
                                   "--out", tmp, "--control", "fixed", "--initial", "sp2_q4"], env=env)
        stack.callback(stop, server)
        wait_for(status)
        assert b"app.js" in request("") and b"api/v1/control" in request("app.js")
        clients = []
        for args in (["--robot", "live", "--data", image], ["--robot", "replay", "--virtual", "--cache", cache]):
            process = subprocess.Popen(robot + args, env=env)
            stack.callback(stop, process)
            clients.append(process)
        wait_for(lambda: applied("sp2_q4", "fixed"))
        request("api/v1/control", {"mode": "fixed", "option": "sp3_q2"})
        wait_for(lambda: applied("sp3_q2", "fixed"))
        wait_for(lambda: status()["bandwidth"]["mbps"])
        for bw, key in ((5, "local"), (1000, "raw")):
            request("api/v1/control", {"mode": "ppo", "bandwidth_mbps": bw})
            wait_for(lambda: applied(key, "ppo"))
        # The split-only policy chooses both the cut and quantization level.
        def split_key():
            s = status()
            d = s["decision"]
            key = s["options"][d["option"]]["key"]
            if "resnet50_split" in d["source"] and key.startswith("sp") and applied(key, "ppo"):
                return key

        request("api/v1/control", {"mode": "ppo", "bandwidth_mbps": 5, "split_only": True})
        slow = wait_for(split_key)
        request("api/v1/control", {"mode": "ppo", "bandwidth_mbps": 1000, "split_only": True})
        wait_for(lambda: split_key() not in (None, slow))
        print(f"Split-only PPO changed from {slow} to {split_key()}")
        request("api/v1/control", {"mode": "ppo"})
        wait_for(lambda: b'"bandwidth_source": "probe"' in request("api/v1/export/agent.jsonl")
                 or b'"bandwidth_source": "traffic"' in request("api/v1/export/agent.jsonl"))
        results = json.loads(request("api/v1/results?n=200"))
        for split in ("sp2_q4", "sp3_q2"):
            option = next(o["id"] for o in status()["options"] if o["key"] == split)
            assert {r["robot"] for r in results if r["option"] == option} == {"live", "replay"}
        assert all(not r["error"] and "top1" in r for r in results)
        print(f"Verified fixed splits, PPO changes, measured bandwidth and {len(results)} inference results")
        stop(server)
        assert server.returncode == 0
        for proc in clients:
            assert proc.wait(timeout=15) == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)

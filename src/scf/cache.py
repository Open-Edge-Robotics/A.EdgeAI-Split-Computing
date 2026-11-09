"""Portable replay of real robot outputs for virtual robots."""
import json
from pathlib import Path
from zipfile import ZipFile


def write_cache(path: Path, model, robot, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    with ZipFile(path, "w") as archive:
        for i, (uid, label, image) in enumerate(samples):
            frame = {"uid": uid, "label": label, "local": None}
            for option in model.options:
                packet, top5, _ = robot.run(option, image, uid)
                if packet is None:
                    frame["local"] = top5
                else:
                    archive.writestr(f"{i}/{option.key}", packet)
            frames.append(frame)
        archive.writestr("index.json", json.dumps({"signature": model.signature, "frames": frames}))


def read_cache(path: Path, model):
    with ZipFile(path) as archive:
        index = json.loads(archive.read("index.json"))
        if index["signature"] != model.signature or not index["frames"]:
            raise ValueError("empty or incompatible replay cache, rebuild with --make-cache")
        result = {o.id: [] for o in model.options}
        for i, frame in enumerate(index["frames"]):
            for o in model.options:
                local = o.spec["kind"] == "local"
                packet = None if local else archive.read(f"{i}/{o.key}")
                top5 = frame["local"] if local else None
                result[o.id].append((frame["uid"], frame["label"], packet, top5))
    return result

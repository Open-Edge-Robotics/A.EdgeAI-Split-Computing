"""Run a ResNet-50 split locally or across a robot and an HTTP edge server."""
import argparse
import json
import urllib.error
import urllib.request

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

from scf.quantization import BIT_WIDTHS, packet_size
from scf.resnet50 import FEATURE_SHAPES, run_head, run_tail, split_resnet50


WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def classify(tail, packet, split):
    logits = run_tail(tail, packet, split)
    index = logits.argmax(dim=1).item()
    return {"class_id": index, "label": WEIGHTS.meta["categories"][index]}


def edge_app(tail, split):
    app = FastAPI()
    limit = packet_size(FEATURE_SHAPES[split], 32)

    @app.post("/infer")
    async def infer(request: Request):
        packet = bytearray()
        async for chunk in request.stream():
            if len(packet) + len(chunk) > limit:
                raise HTTPException(413, "Packet exceeds the split's size limit")
            packet.extend(chunk)
        try:
            return classify(tail, bytes(packet), split)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=FEATURE_SHAPES, default=2)
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="start the edge tail")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    client = commands.add_parser("infer", help="run the head and send its features")
    client.add_argument("image")
    client.add_argument("--bits", type=int, choices=BIT_WIDTHS, default=4)
    client.add_argument("--edge", help="edge URL, omit to run the tail locally")
    args = parser.parse_args()

    head, tail = split_resnet50(resnet50(weights=WEIGHTS), args.split)
    if args.command == "serve":
        del head
        uvicorn.run(edge_app(tail.to(args.device), args.split), host=args.host, port=args.port)
        return

    with Image.open(args.image) as image:
        batch = WEIGHTS.transforms()(image.convert("RGB")).unsqueeze(0)
    packet = run_head(head.to(args.device), batch, args.bits)
    if args.edge:
        request = urllib.request.Request(
            args.edge.rstrip("/") + "/infer", data=packet,
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(512).decode(errors="replace")
            parser.error(f"edge returned HTTP {exc.code} at SP{args.split}: {detail}")
        except urllib.error.URLError as exc:
            parser.error(f"cannot reach edge: {exc.reason}")
    else:
        result = classify(tail.to(args.device), packet, args.split)
    print(json.dumps({"split": args.split, "bits": args.bits, "packet_bytes": len(packet), **result}))


if __name__ == "__main__":
    main()

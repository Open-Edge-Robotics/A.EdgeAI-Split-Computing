"""Message framing: 4-byte magic, header length, body length, JSON header, raw body.

Each message header carries a type field.
"""
from __future__ import annotations

import asyncio
import json
import socket
import struct
import time

MAGIC = b"SCF1"
PREFIX = struct.Struct("!4sIQ")
MAX_HEADER = 1 << 16
MAX_BODY = 16 << 20


class WireError(RuntimeError):
    pass


def encode(header: dict, body: bytes = b"") -> bytes:
    head = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    if len(head) > MAX_HEADER or len(body) > MAX_BODY:
        raise WireError("message exceeds protocol limits")
    return PREFIX.pack(MAGIC, len(head), len(body)) + head + body


def _parse_prefix(raw: bytes) -> tuple[int, int]:
    magic, nh, nb = PREFIX.unpack(raw)
    if magic != MAGIC or not 0 < nh <= MAX_HEADER or nb > MAX_BODY:
        raise WireError("invalid frame prefix")
    return nh, nb


def _parse_header(raw: bytes) -> dict:
    header = json.loads(raw)
    if not isinstance(header, dict) or "type" not in header:
        raise WireError("header must be an object with a type")
    return header


# ---- blocking sockets (robot side) ---------------------------------------------------------

def _exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        block = sock.recv(min(1 << 20, n - len(buf)))
        if not block:
            raise EOFError("connection closed")
        buf.extend(block)
    return bytes(buf)


def send(sock: socket.socket, header: dict, body: bytes = b"") -> int:
    frame = encode(header, body)
    sock.sendall(frame)
    return len(frame)


def receive(sock: socket.socket) -> tuple[dict, bytes]:
    nh, nb = _parse_prefix(_exact(sock, PREFIX.size))
    header = _parse_header(_exact(sock, nh))
    return header, _exact(sock, nb) if nb else b""


# ---- asyncio streams (edge side) -----------------------------------------------------------

async def read(reader: asyncio.StreamReader) -> tuple[dict, bytes, int]:
    """Returns (header, body, frame bytes on the wire)."""
    nh, nb = _parse_prefix(await reader.readexactly(PREFIX.size))
    header = _parse_header(await reader.readexactly(nh))
    body = await reader.readexactly(nb) if nb else b""
    return header, body, PREFIX.size + nh + nb


TIMED_HEAD = 128 << 10  # bytes skipped before timing a transfer: TCP slow start and shaper bursts sit there


async def read_timed(reader: asyncio.StreamReader) -> tuple[dict, bytes, int, float, float | None]:
    """As read, plus the monotonic times the frame prefix arrived and the first TIMED_HEAD bytes of a body of at
    least 2 x TIMED_HEAD had arrived (None for smaller bodies). (body - TIMED_HEAD) / (end - that time) is the sustained transfer rate
    without the head, where an idle connection's slow start and a token-bucket burst would inflate or
    deflate it."""
    nh, nb = _parse_prefix(await reader.readexactly(PREFIX.size))
    t_first = time.monotonic()
    header = _parse_header(await reader.readexactly(nh))
    t_mid = None
    if nb >= 2 * TIMED_HEAD:
        head = await reader.readexactly(TIMED_HEAD)
        t_mid = time.monotonic()
        body = head + await reader.readexactly(nb - TIMED_HEAD)
    else:
        body = await reader.readexactly(nb) if nb else b""
    return header, body, PREFIX.size + nh + nb, t_first, t_mid


async def write(writer: asyncio.StreamWriter, header: dict, body: bytes = b"") -> int:
    frame = encode(header, body)
    writer.write(frame)
    await writer.drain()
    return len(frame)

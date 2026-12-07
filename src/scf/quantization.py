"""Uniform per-channel quantization for NCHW feature maps.

FMQ1 packets are little-endian. The 24-byte header contains the format tag,
bit width, three reserved bytes and four uint32 dimensions. Quantized packets
store N*C minima then N*C maxima (float32), followed by packed codes in C
order, least significant code first. FP32 packets omit the range tables.
"""
from __future__ import annotations

import math
import struct

import numpy as np


BIT_WIDTHS = (2, 4, 8, 32)
_HEADER = struct.Struct("<4sB3x4I")
_MAGIC = b"FMQ1"


def packet_size(shape: tuple[int, ...], bits: int) -> int:
    """Size in bytes, including the header, channel ranges and final padding."""
    if not isinstance(bits, int) or bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be one of {BIT_WIDTHS}")
    if len(shape) != 4 or any(d <= 0 or d >= 2**32 for d in shape):
        raise ValueError("expected a non-empty NCHW shape")
    ranges = 0 if bits == 32 else 8 * shape[0] * shape[1]
    return _HEADER.size + ranges + (math.prod(shape) * bits + 7) // 8


def _pack(codes: np.ndarray, bits: int) -> bytes:
    if bits == 8:
        return codes.tobytes()
    codes = codes.ravel()
    group = 8 // bits
    packed = np.zeros((codes.size + group - 1) // group, dtype=np.uint8)
    for i in range(group):
        part = codes[i::group]
        packed[:part.size] |= part << (i * bits)
    return packed.tobytes()


def _unpack(data: memoryview, count: int, bits: int) -> np.ndarray:
    packed = np.frombuffer(data, dtype=np.uint8)
    if bits == 8:
        return packed
    codes = np.empty(count, dtype=np.uint8)
    group = 8 // bits
    for i in range(group):
        part = codes[i::group]
        part[:] = (packed[:part.size] >> (i * bits)) & ((1 << bits) - 1)
    return codes


def encode_features(features: np.ndarray, bits: int = 4) -> bytes:
    """Encode a batch of floating-point feature maps without calibration data."""
    x = np.asarray(features)
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError("expected a floating-point feature map")
    packet_size(x.shape, bits)
    x = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite float32 values")
    header = _HEADER.pack(_MAGIC, bits, *x.shape)
    if bits == 32:
        return header + x.tobytes()

    low = x.min(axis=(2, 3), keepdims=True)
    high = x.max(axis=(2, 3), keepdims=True)
    # A constant channel has only code 0 and reconstructs exactly to its minimum.
    span = high.astype(np.float64) - low
    span[span == 0] = 1
    scaled = np.subtract(x, low, dtype=np.float64)
    scaled *= ((1 << bits) - 1) / span
    codes = np.rint(scaled, out=scaled).astype(np.uint8)
    ranges = np.stack((low, high)).astype("<f4", copy=False)
    return b"".join((header, ranges.tobytes(), _pack(codes, bits)))


def decode_features(packet: bytes, *, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Validate a packet and restore a writable float32 array for the tail model."""
    if len(packet) < _HEADER.size:
        raise ValueError("truncated feature header")
    magic, bits, n, c, h, w = _HEADER.unpack_from(packet)
    if magic != _MAGIC:
        raise ValueError("unknown feature format")
    shape = (n, c, h, w)
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"expected shape {expected_shape}, received {shape}")
    if len(packet) != packet_size(shape, bits):
        raise ValueError("feature packet length does not match its header")

    body = memoryview(packet)[_HEADER.size:]
    if bits == 32:
        x = np.frombuffer(body, dtype="<f4").reshape(shape)
        if not np.isfinite(x).all():
            raise ValueError("non-finite FP32 features")
        return x.astype(np.float32, copy=True)

    ranges = np.frombuffer(body, dtype="<f4", count=2 * n * c).reshape(2, n, c, 1, 1)
    low, high = ranges
    if not np.isfinite(ranges).all() or np.any(low > high):
        raise ValueError("invalid channel ranges")
    codes = _unpack(body[ranges.nbytes:], math.prod(shape), bits).reshape(shape)
    step = (high.astype(np.float64) - low) / ((1 << bits) - 1)
    return (codes * step + low).astype(np.float32)

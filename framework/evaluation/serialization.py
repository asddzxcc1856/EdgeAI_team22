"""Actual serialized-size measurement (torch.save), the basis of the official compression ratio.

torch.save writes the *entire storage* of every tensor, so views/slices of a big tensor cost the
full storage size -- exactly what the competition would measure. Never estimate from bit width.
"""
from __future__ import annotations

import io
import time

import torch


def serialize(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def deserialize(data: bytes, map_location="cpu"):
    # weights_only=False: compressed objects may be arbitrary python structures (dict/tuple/dataclass).
    return torch.load(io.BytesIO(data), map_location=map_location, weights_only=False)


def serialized_size(obj) -> int:
    return len(serialize(obj))


def timed_serialize(obj):
    t = time.perf_counter()
    data = serialize(obj)
    return data, time.perf_counter() - t


def kv_nbytes(kv) -> int:
    """Original KV bytes: sum over layers of key+value tensor bytes."""
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)

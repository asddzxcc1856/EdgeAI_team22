"""Lossless entropy stage (domain E): walks a compressed object and replaces large uint8 tensors by
zlib-deflated byte tensors; `unwrap` restores them bit-exactly (on the original device).
Only the Python standard library (`zlib`) is used."""
from __future__ import annotations

import zlib

import torch

MIN_BYTES = 4096


def wrap(obj, level: int = 3):
    if isinstance(obj, torch.Tensor):
        if obj.dtype == torch.uint8 and obj.numel() >= MIN_BYTES:
            raw = obj.detach().cpu().contiguous().numpy().tobytes()
            z = zlib.compress(raw, level)
            if len(z) < len(raw):
                return {"__z": torch.frombuffer(bytearray(z), dtype=torch.uint8).clone().to(obj.device),
                        "n": obj.numel(), "shape": tuple(obj.shape)}
        return obj
    if isinstance(obj, dict):
        return {k: wrap(v, level) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(wrap(v, level) for v in obj)
    return obj


def unwrap(obj):
    if isinstance(obj, dict):
        if "__z" in obj:
            dev = obj["__z"].device                      # wherever the loader placed the payload
            raw = zlib.decompress(obj["__z"].cpu().numpy().tobytes())
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().view(obj["shape"]).to(dev)
        return {k: unwrap(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(unwrap(v) for v in obj)
    return obj

"""Group-wise asymmetric min-max quantisation + bit packing (shared by several methods).

x_hat = code * scale + zero,   scale = (max - min) / (2^b - 1),   zero = min   (per group)
scale/zero are stored in fp16 (and codes are computed with the fp16-rounded values so that
encoder and decoder agree exactly).
"""
from __future__ import annotations

import torch

F16_MAX = 65000.0


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes (any shape) -> flat packed uint8 (8//bits codes per byte)."""
    flat = codes.reshape(-1)
    if bits == 8:
        return flat.contiguous()
    per = 8 // bits
    pad = (-flat.numel()) % per
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    sh = torch.arange(per, device=flat.device, dtype=torch.uint8) * bits
    return (flat.view(-1, per) << sh).sum(1, dtype=torch.int32).to(torch.uint8)


def unpack(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    if bits == 8:
        return packed[:numel]
    per = 8 // bits
    sh = torch.arange(per, device=packed.device, dtype=torch.uint8) * bits
    mask = (1 << bits) - 1
    return ((packed.unsqueeze(1) >> sh) & mask).reshape(-1)[:numel]


def quantize(x: torch.Tensor, bits: int, dim: int):
    """x float32; groups = slices along `dim`. -> (packed, scale16, zero16)."""
    lo = x.amin(dim=dim, keepdim=True).clamp(-F16_MAX, F16_MAX)
    hi = x.amax(dim=dim, keepdim=True).clamp(-F16_MAX, F16_MAX)
    levels = (1 << bits) - 1
    scale = ((hi - lo) / levels).clamp_min(1e-8).half()
    zero = lo.half()
    codes = ((x - zero.float()) / scale.float()).round().clamp_(0, levels).to(torch.uint8)
    return pack(codes, bits), scale, zero


def dequantize(packed, scale, zero, bits: int, shape) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    codes = unpack(packed, bits, n).view(shape).float()
    return codes * scale.float() + zero.float()

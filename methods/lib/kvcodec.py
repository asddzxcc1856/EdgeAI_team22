"""KIVI-style codec for one K or V tensor [1,H,T,D] (+ optional low-rank residual, GEAR-style).

Key  : per-channel quantisation -- groups of G consecutive TOKENS share (scale, zero) for each channel.
Value: per-token quantisation   -- groups of Gv consecutive CHANNELS share (scale, zero) for each token.
The last `T - n_q` tokens (n_q = floor((T-R)/G)*G) stay in original precision ("residual window").
mode="token" quantises keys per-token as well (ablation of KIVI's key design).
bits=16 means raw passthrough.
"""
from __future__ import annotations

import torch

from . import quant as Q


def _lowrank(res2d: torch.Tensor, r: int):
    torch.manual_seed(0)
    U, S, V = torch.svd_lowrank(res2d, q=r, niter=2)
    return (U * S).half(), V.t().contiguous().half()


def encode(x: torch.Tensor, kind: str, bits: int, G: int = 32, R: int = 0, rank: int = 0,
           key_mode: str = "channel") -> dict:
    if bits >= 16:
        return {"raw": x}
    B, H, T, D = x.shape
    n_q = max(0, ((T - R) // G) * G)
    out = {"bits": bits, "kind": kind, "G": G, "dtype": str(x.dtype).split(".")[-1], "n_q": n_q,
           "res": x[:, :, n_q:].clone()}
    if n_q == 0:
        return out
    xq = x[:, :, :n_q].float()
    if kind == "key" and key_mode == "channel":
        xr = xq.view(B, H, n_q // G, G, D)
        p, s, z = Q.quantize(xr, bits, dim=3)
        shape = xr.shape
    else:                                   # value (and ablation key): groups along channels
        g = min(G, D)
        xr = xq.view(B, H, n_q, D // g, g)
        p, s, z = Q.quantize(xr, bits, dim=4)
        shape = xr.shape
    out.update(p=p, s=s, z=z, shape=tuple(shape), mode=("channel" if kind == "key" and key_mode == "channel" else "token"))
    if rank > 0:
        deq = Q.dequantize(p, s, z, bits, shape).view(B, H, n_q, D)
        res = (xq - deq).permute(0, 2, 1, 3).reshape(n_q, H * D)
        out["A"], out["Bm"] = _lowrank(res, min(rank, n_q, H * D))
    return out


def decode(d: dict) -> torch.Tensor:
    if "raw" in d:
        return d["raw"]
    dt = getattr(torch, d["dtype"])
    if d["n_q"] == 0:
        return d["res"]
    x = Q.dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])
    B, H = d["shape"][0], d["shape"][1]
    D = d["res"].shape[-1]
    x = x.reshape(B, H, d["n_q"], D)
    if "A" in d:
        low = (d["A"].float() @ d["Bm"].float()).view(d["n_q"], H, D).permute(1, 0, 2).unsqueeze(0)
        x = x + low
    return torch.cat([x.to(dt), d["res"]], dim=2)

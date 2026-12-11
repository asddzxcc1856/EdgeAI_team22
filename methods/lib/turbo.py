"""TurboQuant-MSE and PolarQuant-style codecs (re-implemented from the papers; no official code).

TurboQuant (Zandieh et al., ICLR 2026), MSE variant: x -> (||x||, u=x/||x||); y = Pi u with Pi a seeded random orthogonal
matrix (randomised Hadamard: H * diag(random signs)); coordinates of y are ~N(0, 1/d); each coordinate is quantised to a
Lloyd-Max codebook for N(0, 1/d) at `bits` bits (computed once, deterministic). Stored: packed indices + fp16 norm per vector.
The QJL residual stage is NOT implemented (OScaR reports it hurts; paper marks it optional).

PolarQuant-style (adapted from the description of Han et al., NeurIPS 2025): K channel pairs (i, i+d/2) -> polar (r, theta);
theta uniformly quantised with `bt` bits over [-pi, pi), r min-max quantised with `br` bits per (head, pair, 32-token group).
"""
from __future__ import annotations

import math

import torch

from . import entropy, quant

D = 128


def _hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


_cache = {}


def _rotation(dev, seed=0):
    key = (str(dev), seed)
    if key not in _cache:
        g = torch.Generator().manual_seed(seed)
        signs = (torch.randint(0, 2, (D,), generator=g) * 2 - 1).float()
        _cache[key] = (_hadamard(D) * signs[None, :]).to(dev)          # orthogonal: H diag(s)
    return _cache[key]


def _lloyd_max(bits, iters=200):
    """Lloyd-Max levels for a standard normal (scaled by 1/sqrt(D) at use)."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(400000, generator=g)
    k = 1 << bits
    c = torch.quantile(x, (torch.arange(k) + 0.5) / k)
    for _ in range(iters):
        b = (c[1:] + c[:-1]) / 2
        idx = torch.bucketize(x, b)
        c = torch.stack([x[idx == i].mean() if (idx == i).any() else c[i] for i in range(k)])
    return c


_cb = {}


def _codebook(bits, dev):
    if bits not in _cb:
        _cb[bits] = _lloyd_max(bits)
    return _cb[bits].to(dev) / math.sqrt(D)


def tq_encode(x, bits):                     # x [1,H,T,D]
    xf = x.float()
    n = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    y = (xf / n) @ _rotation(x.device).t()
    cb = _codebook(bits, x.device)
    bnd = (cb[1:] + cb[:-1]) / 2
    idx = torch.bucketize(y, bnd).to(torch.uint8)
    return {"p": quant.pack(idx, bits) if bits in (1, 2, 4, 8) else _pack3(idx, bits), "n": n.half(), "bits": bits, "shape": tuple(x.shape)}


def tq_decode(d, dev=None):
    bits, shape = d["bits"], d["shape"]
    numel = 1
    for s in shape:
        numel *= s
    idx = (quant.unpack(d["p"], bits, numel) if bits in (1, 2, 4, 8) else _unpack3(d["p"], numel)).view(shape).long()
    cb = _codebook(bits, d["p"].device)
    y = cb[idx]
    return ((y @ _rotation(d["p"].device)) * d["n"].float()).to(torch.bfloat16)


def _pack3(idx, bits):                      # 3-bit = 2-bit plane + 1-bit plane (exact 3 bits/value)
    lo, hi = idx & 3, idx >> 2
    return torch.cat([quant.pack(lo, 2), quant.pack(hi, 1)])


def _unpack3(p, numel):
    n2 = (numel + 3) // 4
    lo = quant.unpack(p[:n2], 2, numel)
    hi = quant.unpack(p[n2:], 1, numel)
    return lo | (hi << 2)


# ---- PolarQuant-style key codec ----
def polar_encode(k, bt=3, br=3, group=32):
    B, H, T, Dd = k.shape
    h = Dd // 2
    a, b = k[..., :h].float(), k[..., h:].float()
    r = torch.sqrt(a * a + b * b)
    th = torch.atan2(b, a)
    lv = (1 << bt)
    ti = ((th + math.pi) / (2 * math.pi) * lv).floor().clamp(0, lv - 1).to(torch.uint8)
    Tg = (T // group) * group
    rg = r[:, :, :Tg].reshape(B, H, Tg // group, group, h)
    p, s, z = quant.quantize(rg, br, dim=3)
    return {"t": quant.pack(ti, bt), "bt": bt, "tshape": tuple(ti.shape),
            "rp": p, "rs": s, "rz": z, "br": br, "rshape": tuple(rg.shape), "rtail": r[:, :, Tg:].half(), "Tg": Tg}


def polar_decode(d):
    numel = 1
    for s in d["tshape"]:
        numel *= s
    ti = quant.unpack(d["t"], d["bt"], numel).view(d["tshape"]).float()
    lv = (1 << d["bt"])
    th = (ti + 0.5) / lv * 2 * math.pi - math.pi
    rg = quant.dequantize(d["rp"], d["rs"], d["rz"], d["br"], d["rshape"])
    B, H = rg.shape[0], rg.shape[1]
    r = torch.cat([rg.reshape(B, H, d["Tg"], -1), d["rtail"].float()], 2)
    return torch.cat([r * th.cos(), r * th.sin()], -1).to(torch.bfloat16)


def make_compressor(cfg: dict):
    mode = cfg.get("mode", "turbo")
    kb, vb = cfg.get("k_bits", 3), cfg.get("v_bits", 3)
    res = cfg.get("residual", 64)
    zl = cfg.get("zlib", 0)

    class KVCompressor:
        query_window = 64
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            layers = []
            for k, v in kv:
                T = k.shape[2]
                Tq = max(0, T - res)
                Tq = (Tq // 32) * 32 if mode == "polar" else Tq
                e = {"Tq": Tq, "k_res": k[:, :, Tq:].clone(), "v_res": v[:, :, Tq:].clone()}
                if Tq > 0:
                    e["k"] = polar_encode(k[:, :, :Tq], cfg.get("bt", 3), cfg.get("br", 3)) if mode == "polar" else tq_encode(k[:, :, :Tq], kb)
                    e["v"] = tq_encode(v[:, :, :Tq], vb)
                layers.append(e)
            out = {"layers": layers}
            return entropy.wrap(out, zl) if zl else out

        def decompress(self, c):
            c = entropy.unwrap(c) if zl else c
            out = []
            for e in c["layers"]:
                if "k" in e:
                    k = polar_decode(e["k"]) if mode == "polar" else tq_decode(e["k"])
                    out.append((torch.cat([k, e["k_res"]], 2), torch.cat([tq_decode(e["v"]), e["v_res"]], 2)))
                else:
                    out.append((e["k_res"], e["v_res"]))
            return out

    return KVCompressor

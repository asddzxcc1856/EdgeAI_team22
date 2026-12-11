"""KVTC (Staniszewski & Lancucki, ICLR 2026) re-implemented from the paper (no official code found).
Classification: *Faithful-in-spirit reimplementation, with documented deviations*:
  paper                                   -> here
  PCA over l layers x h heads (de-RoPE'd)  -> one PCA per (layer, K|V) over the 8 KV heads concatenated (p = 1024)
  DP bit allocation, group sizes 1..1024   -> DP over fixed groups of 16 PCA coordinates, bits in {0,1,2,4,8}
  per-group 16-bit shift/scale             -> per (layer, group) min/max computed on the prompt (fp16 shift+scale)
  DEFLATE via nvCOMP (GPU)                 -> zlib on the packed bytes (stdlib)
  sink/recent tokens excluded              -> first SINK and last RECENT tokens are kept in bf16
Calibration (methods/kvtc/calibrate.py) writes assets.pt: mean, truncated basis V (fp16), per-group bit allocations.
"""
from __future__ import annotations

import math
import os
import zlib

import torch

SINK, RECENT, GROUP = 4, 128, 16
THETA, HD = 1_000_000.0, 128


def _rope(x, sign):          # x [..., T, HD], rotate by sign*theta(pos); sign=-1 undoes RoPE (HF rotate_half layout)
    T = x.shape[-2]
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=x.device, dtype=torch.float32) / HD))
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    h = HD // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + sign * rot * sin


def _pack(codes, bits):
    flat = codes.reshape(-1).to(torch.uint8)
    if bits == 8:
        return flat
    per = 8 // bits
    pad = (-flat.numel()) % per
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    sh = torch.arange(per, device=flat.device, dtype=torch.uint8) * bits
    return (flat.view(-1, per) << sh).sum(1, dtype=torch.int32).to(torch.uint8)


def _unpack(packed, bits, n):
    if bits == 8:
        return packed[:n]
    per = 8 // bits
    sh = torch.arange(per, device=packed.device, dtype=torch.uint8) * bits
    return ((packed.unsqueeze(1) >> sh) & ((1 << bits) - 1)).reshape(-1)[:n]


def load_assets(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
    return torch.load(path, map_location="cpu")


def make_compressor(budget: str = "b4", assets_path=None, zl: int = 3, sink: int = SINK, recent: int = RECENT):
    class KVCompressor:
        query_window = 64

        def __init__(self, model=None, tokenizer=None):
            self.A = load_assets(assets_path)
            self.dev = None

        def _a(self, name, l, dev):
            t = self.A[name][l]
            return t.to(dev)

        def _enc(self, x, l, which, dev):         # x [T, 1024] float (de-RoPE'd for K)
            V = self.A["V_" + which][l].to(dev).float()          # [1024, r]
            mu = self.A["mu_" + which][l].to(dev).float()
            bits = self.A["bits_" + which][budget][l]            # list[int] per group
            Dm = (x - mu) @ V                                     # [T, r]
            out = {"g": []}
            for gi, b in enumerate(bits):
                if b == 0:
                    continue
                blk = Dm[:, gi * GROUP:(gi + 1) * GROUP]
                lo, hi = blk.min(), blk.max()
                lv = (1 << b) - 1
                sc = ((hi - lo) / lv).clamp_min(1e-8).half()
                zr = lo.half()
                codes = ((blk - zr.float()) / sc.float()).round().clamp(0, lv)
                out["g"].append((gi, b, sc, zr, _pack(codes, b)))
            return out

        def compress(self, kv, queries, info):
            layers = []
            for l, (k, v) in enumerate(kv):
                dev = k.device
                T = k.shape[2]
                e = {"T": T}
                lo, hi = min(sink, T), max(min(sink, T), T - recent)
                e["k_head"], e["v_head"] = k[:, :, :lo].clone(), v[:, :, :lo].clone()
                e["k_tail"], e["v_tail"] = k[:, :, hi:].clone(), v[:, :, hi:].clone()
                if hi > lo:
                    # undo RoPE with the ORIGINAL positions of the middle tokens
                    kk = k[0].float()                                         # [H, T, D]
                    kk = _rope(kk, -1)[:, lo:hi]                              # de-RoPE then slice
                    xk = kk.permute(1, 0, 2).reshape(hi - lo, -1)             # [Tm, H*D]
                    xv = v[0, :, lo:hi].float().permute(1, 0, 2).reshape(hi - lo, -1)
                    e["k"], e["v"] = self._enc(xk, l, "k", dev), self._enc(xv, l, "v", dev)
                layers.append(e)
            res = {"layers": layers}
            return _zwrap(res, zl) if zl else res

        def _dec(self, d, l, which, Tm, dev):
            V = self.A["V_" + which][l].to(dev).float()
            mu = self.A["mu_" + which][l].to(dev).float()
            r = V.shape[1]
            Dm = torch.zeros(Tm, r, device=dev)
            for gi, b, sc, zr, packed in d["g"]:
                codes = _unpack(packed, b, Tm * GROUP).view(Tm, GROUP).float()
                Dm[:, gi * GROUP:(gi + 1) * GROUP] = codes * sc.float() + zr.float()
            return Dm @ V.t() + mu

        def decompress(self, c):
            c = _zunwrap(c) if zl else c
            out = []
            for l, e in enumerate(c["layers"]):
                T = e["T"]
                dev = e["k_head"].device
                if "k" in e:
                    Tm = T - e["k_head"].shape[2] - e["k_tail"].shape[2]
                    xk = self._dec(e["k"], l, "k", Tm, dev).view(Tm, 8, HD).permute(1, 0, 2)
                    xv = self._dec(e["v"], l, "v", Tm, dev).view(Tm, 8, HD).permute(1, 0, 2)
                    lo = e["k_head"].shape[2]
                    # re-apply RoPE with original positions lo .. lo+Tm
                    full = torch.zeros(8, T, HD, device=dev)
                    full[:, lo:lo + Tm] = xk
                    kk = _rope(full, +1)[:, lo:lo + Tm]
                    k = torch.cat([e["k_head"][0], kk.to(torch.bfloat16), e["k_tail"][0]], 1)[None]
                    v = torch.cat([e["v_head"][0], xv.to(torch.bfloat16), e["v_tail"][0]], 1)[None]
                else:
                    k = torch.cat([e["k_head"], e["k_tail"]], 2)
                    v = torch.cat([e["v_head"], e["v_tail"]], 2)
                out.append((k, v))
            return out

    return KVCompressor


# ---- lossless zlib stage (same as methods/lib/entropy.py, inlined so this file is self-contained) ----
def _zwrap(obj, level):
    if isinstance(obj, torch.Tensor):
        if obj.dtype == torch.uint8 and obj.numel() >= 2048:
            raw = obj.detach().cpu().contiguous().numpy().tobytes()
            z = zlib.compress(raw, level)
            if len(z) < len(raw):
                return {"__z": torch.frombuffer(bytearray(z), dtype=torch.uint8).clone().to(obj.device), "shape": tuple(obj.shape)}
        return obj
    if isinstance(obj, dict):
        return {k: _zwrap(v, level) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_zwrap(v, level) for v in obj)
    return obj


def _zunwrap(obj):
    if isinstance(obj, dict):
        if "__z" in obj:
            dev = obj["__z"].device
            raw = zlib.decompress(obj["__z"].cpu().numpy().tobytes())
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().view(obj["shape"]).to(dev)
        return {k: _zunwrap(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_zunwrap(v) for v in obj)
    return obj


_Impl = make_compressor('a1.0', recent=128)


class KVCompressor:
    query_window = 64

    def __init__(self, model=None, tokenizer=None):
        self._impl = _Impl(model, tokenizer)

    def compress(self, kv, queries, info):
        return self._impl.compress(kv, queries, info)

    def decompress(self, compressed):
        return self._impl.decompress(compressed)

"""xKV-style cross-layer low-rank KV compression (algorithm of the official `fake_svd` /
`grouped_layer_merging` in abdelfattah-lab/xKV, re-implemented to emit a REAL compressed object).

For a group of G consecutive layers the per-layer [H, T, D] tensors are concatenated along heads and reshaped
to a [T, G*H*D] matrix X. X ~= (U sqrt(S)) (sqrt(S) V^T) with rank r; only the two thin factors are stored
(optionally group-quantised to `lat_bits`). Reconstruction needs no model weights.
bytes/group = (T + G*H*D) * r * (lat_bits/8)   vs   T * G*H*D * 2 originally.
"""
from __future__ import annotations

import torch

from . import entropy, quant


def _enc_mat(x: torch.Tensor, bits: int):
    if bits >= 16:
        return {"w": x.to(torch.float16)}
    p, s, z = quant.quantize(x.float(), bits, dim=1)
    return {"p": p, "s": s, "z": z, "shape": tuple(x.shape), "bits": bits}


def _dec_mat(d) -> torch.Tensor:
    if "w" in d:
        return d["w"].float()
    return quant.dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])


def _factor(x: torch.Tensor, rank: int, niter: int, energy: float = 0.0):
    """energy > 0 (STAR-KV-style adaptive rank, here by a spectral-energy threshold instead of the paper's learned soft
    threshold): keep the smallest r <= rank whose cumulative sigma^2 reaches `energy` of the captured spectrum."""
    r = min(rank, min(x.shape))
    u, s, v = torch.svd_lowrank(x, q=min(r + 8, min(x.shape)), niter=niter)
    if energy > 0:
        e = (s[:r] ** 2).cumsum(0) / (s[:r] ** 2).sum()
        r = int((e < energy).sum().item()) + 1
    u, s, v = u[:, :r], s[:r], v[:, :r]
    rs = s.sqrt()
    return u * rs, (v * rs).t()                  # [T, r], [r, C]


def make_compressor(cfg: dict):
    G = cfg.get("group_layers", 4)
    rk, rv = cfg.get("rank_k", 384), cfg.get("rank_v", 576)
    lb = cfg.get("lat_bits", 16)
    niter = cfg.get("niter", 2)
    zl = cfg.get("zlib", 0)
    en = cfg.get("energy", 0.0)

    class KVCompressor:
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            L, groups = len(kv), []
            for s in range(0, L, G):
                lay = kv[s:s + G]
                H, T, D = lay[0][0].shape[1], lay[0][0].shape[2], lay[0][0].shape[3]
                ent = {"n": len(lay), "H": H, "T": T, "D": D}
                for name, i, r in (("k", 0, rk), ("v", 1, rv)):
                    x = torch.cat([l[i][0] for l in lay], dim=0)                       # [n*H, T, D]
                    x = x.transpose(0, 1).reshape(T, -1).float()                    # [T, n*H*D]
                    a, b = _factor(x, r, niter, en)
                    ent[name] = (_enc_mat(a, lb), _enc_mat(b, lb))
                groups.append(ent)
            res = {"groups": groups}
            return entropy.wrap(res, zl) if zl else res

        def decompress(self, c):
            c = entropy.unwrap(c) if zl else c
            out = []
            for e in c["groups"]:
                n, H, T, D = e["n"], e["H"], e["T"], e["D"]
                rec = []
                for name in ("k", "v"):
                    a, b = e[name]
                    x = (_dec_mat(a) @ _dec_mat(b)).view(T, n * H, D).transpose(0, 1)   # [n*H, T, D]
                    rec.append(x.view(n, H, T, D).unsqueeze(1).to(torch.bfloat16))      # [n,1,H,T,D]
                for i in range(n):
                    out.append((rec[0][i], rec[1][i]))
            return out

    return KVCompressor

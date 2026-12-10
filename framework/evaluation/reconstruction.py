"""Tensor-level reconstruction diagnostics (NOT a substitute for LM quality)."""
from __future__ import annotations

import torch

EPS = 1e-12


def tensor_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    """a = original, b = reconstructed (same shape)."""
    a32, b32 = a.float(), b.float()
    d = b32 - a32
    sq = d.pow(2).sum().item()
    n = a32.numel()
    an = a32.pow(2).sum().item()
    cos = torch.nn.functional.cosine_similarity(a32.flatten(), b32.flatten(), dim=0, eps=EPS).item()
    return {"mse": sq / n, "mae": d.abs().sum().item() / n,
            "rel_err": (sq ** 0.5) / max(an ** 0.5, EPS), "max_abs": d.abs().max().item(),
            "cosine": cos, "finite": bool(torch.isfinite(b32).all())}


def per_head_rel_err(a, b) -> list:
    """Per-KV-head relative L2 error for [B, H, T, D] tensors."""
    d = (b.float() - a.float()).pow(2).sum(dim=(0, 2, 3)).sqrt()
    n = a.float().pow(2).sum(dim=(0, 2, 3)).sqrt().clamp_min(EPS)
    return (d / n).tolist()


def _dev(x, device):
    return x if device is None else x.to(device, non_blocking=True)


def kv_reconstruction(orig_kv, rec_kv, device=None) -> dict:
    """Aggregate + per-layer + per-head metrics for key and value.
    `device`: compute the metrics there (data is moved layer by layer; results are identical)."""
    out = {"per_layer": [], "per_head_key": [], "per_head_value": []}
    agg = {"key": [], "value": []}
    for (k, v), (rk, rv) in zip(orig_kv, rec_kv):
        k, v, rk, rv = (_dev(x, device) for x in (k, v, rk, rv))
        mk, mv = tensor_metrics(k, rk), tensor_metrics(v, rv)
        agg["key"].append(mk); agg["value"].append(mv)
        out["per_layer"].append({"key_rel_err": mk["rel_err"], "value_rel_err": mv["rel_err"]})
        out["per_head_key"].append(per_head_rel_err(k, rk))
        out["per_head_value"].append(per_head_rel_err(v, rv))
    for name in ("key", "value"):
        ms = agg[name]
        out[name] = {"mse": _mean(ms, "mse"), "mae": _mean(ms, "mae"), "rel_err": _mean(ms, "rel_err"),
                     "max_abs": max(m["max_abs"] for m in ms), "cosine": _mean(ms, "cosine"),
                     "finite": all(m["finite"] for m in ms)}
    return out


def _mean(ms, k):
    return sum(m[k] for m in ms) / len(ms)

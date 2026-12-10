"""Attention-level evaluation (Level 2): how much does compressed KV change attention?

O = softmax(Q K^T / sqrt(d)) V    vs    O^ = softmax(Q K^^T / sqrt(d)) V^
GQA: each KV head serves num_q_heads/num_kv_heads query heads. Queries are treated as the
trailing window (no causal mask inside the window; documented simplification).
"""
from __future__ import annotations

import math

import torch

EPS = 1e-12


def _attn(q, k, v):
    """q [1,Hq,Tq,D], k/v [1,Hkv,T,D] -> (probs [1,Hq,Tq,T], out [1,Hq,Tq,D]) in float32."""
    hq, hkv = q.shape[1], k.shape[1]
    g = hq // hkv
    k = k.float().repeat_interleave(g, dim=1)
    v = v.float().repeat_interleave(g, dim=1)
    p = torch.softmax(q.float() @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
    return p, p @ v


def layer_attention_metrics(q, k, v, rk, rv) -> dict:
    p, o = _attn(q, k, v)
    rp, ro = _attn(q, rk, rv)
    mse = (ro - o).pow(2).mean().item()
    rel = ((ro - o).pow(2).sum().sqrt() / o.pow(2).sum().sqrt().clamp_min(EPS)).item()
    kl = (p * (torch.log(p.clamp_min(EPS)) - torch.log(rp.clamp_min(EPS)))).sum(-1).mean().item()
    cos = torch.nn.functional.cosine_similarity(o.flatten(1), ro.flatten(1), dim=1, eps=EPS).mean().item()
    # error vs token position: mean abs prob shift in 8 position buckets
    T = p.shape[-1]
    shift = (rp - p).abs().sum(dim=(0, 1, 2))
    edges = torch.linspace(0, T, 9).long().tolist()
    pos = [shift[a:b].sum().item() / max(1, p.shape[1] * p.shape[2]) for a, b in zip(edges[:-1], edges[1:])]
    return {"out_mse": mse, "out_rel_err": rel, "attn_kl": kl, "out_cosine": cos, "pos_shift": pos}


def attention_metrics(queries, orig_kv, rec_kv, device=None) -> dict:
    mv = (lambda x: x) if device is None else (lambda x: x.to(device))
    per = [layer_attention_metrics(mv(q), mv(k), mv(v), mv(rk), mv(rv))
           for q, (k, v), (rk, rv) in zip(queries, orig_kv, rec_kv)]
    n = len(per)
    mean = lambda key: sum(m[key] for m in per) / n
    return {"out_mse": mean("out_mse"), "out_rel_err": mean("out_rel_err"), "attn_kl": mean("attn_kl"),
            "out_cosine": mean("out_cosine"), "per_layer_out_rel_err": [m["out_rel_err"] for m in per],
            "pos_shift": [sum(m["pos_shift"][i] for m in per) / n for i in range(8)]}

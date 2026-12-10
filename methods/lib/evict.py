"""Token-selection helpers. Evicted tokens are *not stored*; decompress zero-fills them to restore
the full [1,H,T,D] shape that the interface expects (so this is an 'adapted' form of eviction)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def streaming_indices(T: int, keep: int, sink: int = 4) -> torch.Tensor:
    keep = min(keep, T)
    sink = min(sink, keep)
    return torch.cat([torch.arange(sink), torch.arange(T - (keep - sink), T)])


def snapkv_indices(q, k, keep: int, pool: int = 7, sink: int = 4) -> torch.Tensor:
    """q [1,Hq,Tq,D] window queries (the last Tq positions), k [1,Hkv,T,D] -> idx [Hkv, keep] sorted.
    score_j = sum over window queries & grouped q-heads of causal softmax attention to key j,
    avg-pooled (kernel `pool`) over neighbouring tokens; window tokens are always kept."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    keep = min(keep, T)
    Tq = min(Tq, T, keep)
    q = q[:, :, -Tq:].float()
    g = Hq // Hkv
    kk = k.float().repeat_interleave(g, dim=1)
    logits = q @ kk.transpose(-1, -2) / math.sqrt(q.shape[-1])            # [1,Hq,Tq,T]
    dev = q.device
    pos_q = torch.arange(T - Tq, T, device=dev).view(Tq, 1)
    mask = torch.arange(T, device=dev).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    score = p.sum(dim=2).view(1, Hkv, g, T).sum(dim=2)[0]                  # [Hkv, T]
    if pool > 1:
        score = F.avg_pool1d(score.unsqueeze(0), pool, stride=1, padding=pool // 2).squeeze(0)[:, :T]
    score[:, T - Tq:] = float("inf")                                        # keep observation window
    score[:, :min(sink, T)] = float("inf")                                  # keep sink tokens
    idx = score.topk(keep, dim=-1).indices.sort(dim=-1).values
    return idx


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [1,H,T,D], idx [H,k] -> [1,H,k,D]"""
    return torch.gather(x, 2, idx.view(1, *idx.shape, 1).expand(1, -1, -1, x.shape[-1]))


def scatter_zero(xk: torch.Tensor, idx: torch.Tensor, T: int) -> torch.Tensor:
    out = xk.new_zeros(1, xk.shape[1], T, xk.shape[-1])
    out.scatter_(2, idx.view(1, *idx.shape, 1).expand(1, -1, -1, xk.shape[-1]), xk)
    return out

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


def adakv_indices(q, k, keep: int, pool: int = 7, sink: int = 4, alpha: float = 0.2):
    """Ada-KV head-adaptive budget (Feng et al., NeurIPS 2025; allocation logic mirrors the official
    `update_kv_gqa` of FFY0/AdaKV): per KV head, SnapKV window scores outside the observation window are sorted;
    the top Hkv*(keep-W) scores over ALL heads jointly decide how many tokens each head keeps; the count is then
    blended with a uniform floor: cap_h = round(n_h*(1-alpha) + alpha*(keep-W)). Window and sink are always kept.
    -> (idx [Hkv, Lmax] int64 padded with 0, cnt [Hkv] number of valid entries (including window/sink))."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    Tq = min(Tq, T)
    base = max(1, min(keep, T) - Tq)
    g = Hq // Hkv
    qq = q[:, :, -Tq:].float()
    kk = k.float().repeat_interleave(g, dim=1)
    logits = qq @ kk.transpose(-1, -2) / math.sqrt(qq.shape[-1])
    pos_q = torch.arange(T - Tq, T, device=q.device).view(Tq, 1)
    mask = torch.arange(T, device=q.device).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    score = p.sum(dim=2).view(1, Hkv, g, T).sum(dim=2)[0]
    if pool > 1:
        score = F.avg_pool1d(score.unsqueeze(0), pool, stride=1, padding=pool // 2).squeeze(0)[:, :T]
    score = score[:, :T - Tq].clone()
    score[:, :min(sink, T - Tq)] = float("inf")
    L = score.shape[1]
    if base >= L:
        idx = torch.arange(T, device=q.device).unsqueeze(0).expand(Hkv, -1).contiguous()
        return idx, torch.full((Hkv,), T, device=q.device, dtype=torch.long)
    srt, order = score.sort(dim=-1, descending=True)
    top = torch.topk(srt.reshape(-1), k=Hkv * base).indices // L
    cnt = torch.zeros(Hkv, device=q.device, dtype=torch.long).scatter_add_(0, top, torch.ones_like(top))
    floor = int(base * alpha)
    cap = torch.round(cnt.float() * (1 - alpha) + floor).long().clamp(1, L)
    Lm = int(cap.max()) + Tq
    idx = torch.zeros(Hkv, Lm, dtype=torch.long, device=q.device)
    for h in range(Hkv):
        sel = order[h, :cap[h]].sort().values
        idx[h, :cap[h]] = sel
        idx[h, cap[h]:cap[h] + Tq] = torch.arange(T - Tq, T, device=q.device)
    return idx, cap + Tq


def think_channels(q, k, prune: float):
    """ThinK (Xu et al., 2024; query-driven key-channel pruning). Score of channel c for a KV head =
    sum over its query-group heads of || Q_obs[:, c] (K[:, c])^T ||_F = ||Q_obs[:, c]||_2 * ||K[:, c]||_2.
    Keep the top round(D*(1-prune)) channels. q [1,Hq,Tq,D], k [1,Hkv,T,D] -> idx [Hkv, keep] sorted."""
    Hkv, D = k.shape[1], k.shape[3]
    Hq = q.shape[1]
    g = Hq // Hkv
    qn = q.float().norm(dim=2).view(1, Hkv, g, D).sum(2)[0]        # [Hkv, D]
    kn = k.float().norm(dim=2)[0]                                   # [Hkv, D]
    keep = max(1, int(round(D * (1 - prune))))
    return (qn * kn).topk(keep, dim=-1).indices.sort(dim=-1).values


def chunkkv_indices(q, k, keep: int, chunk: int = 10, pool: int = 1, sink: int = 4):
    """ChunkKV-style (Liu et al., NeurIPS 2025; re-implemented from the description, no PDF/official code reviewed):
    token scores = SnapKV window attention; a chunk's score = mean token score; whole chunks are kept (semantic units),
    window and sink always kept. -> idx [Hkv, keep] sorted (same count per head)."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    keep = min(keep, T)
    Tq = min(Tq, T, keep)
    g = Hq // Hkv
    qq = q[:, :, -Tq:].float()
    logits = qq @ k.float().repeat_interleave(g, dim=1).transpose(-1, -2) / math.sqrt(qq.shape[-1])
    pos_q = torch.arange(T - Tq, T, device=q.device).view(Tq, 1)
    mask = torch.arange(T, device=q.device).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    score = p.sum(dim=2).view(1, Hkv, g, T).sum(dim=2)[0]                    # [Hkv, T]
    nb = T // chunk
    cs = score[:, :nb * chunk].reshape(Hkv, nb, chunk).mean(-1)               # chunk scores
    tok = cs.repeat_interleave(chunk, dim=1)
    full = torch.cat([tok, score[:, nb * chunk:]], dim=1)
    full[:, T - Tq:] = float("inf")
    full[:, :min(sink, T)] = float("inf")
    return full.topk(keep, dim=-1).indices.sort(dim=-1).values


def duo_like_heads(q, k, window: int = 64, sink: int = 4, thresh: float = 0.5):
    """DuoAttention/RazorAttention-style head classification WITHOUT offline profiling (adapted): a KV head is 'streaming'
    when >= thresh of the window queries' attention mass falls on sink + recent tokens; else 'retrieval'.
    -> bool [Hkv] (True = streaming)."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    g = Hq // Hkv
    qq = q.float()
    logits = qq @ k.float().repeat_interleave(g, dim=1).transpose(-1, -2) / math.sqrt(qq.shape[-1])
    pos_q = torch.arange(T - Tq, T, device=q.device).view(Tq, 1)
    mask = torch.arange(T, device=q.device).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)           # [1,Hq,Tq,T]
    loc = torch.zeros(T, dtype=torch.bool, device=q.device)
    loc[:sink] = True
    loc[max(0, T - window - Tq):] = True
    mass = (p[0] * loc.view(1, 1, T)).sum(-1).mean(-1)                           # [Hq]
    return mass.view(Hkv, g).mean(-1) >= thresh


def obs_scores(mode, q, k, chunk=256, alpha=0.15, iters=8, window=64):
    """Full-prefill attention statistics for observe_prefill-based selection (per layer).
    q [1,Hq,T,D], k [1,Hkv,T,D] -> score [Hkv, T].
      h2o  : H2O (Zhang et al. 2023) cumulative attention  s_j = sum_i A_ij over all queries i >= j
      tova : TOVA (Oren et al. 2024) attention of the LAST query only
      prkv : personalised PageRank on the head-averaged attention graph (PRKV-style, adapted from the description):
             p <- alpha*e + (1-alpha)*A^T p , e = uniform on the last `window` tokens; A = causal attention (row i = query i)."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq = q.shape[1]
    g = Hq // Hkv
    scale = 1.0 / math.sqrt(q.shape[-1])
    kk = k.float().repeat_interleave(g, dim=1)
    if mode == "tova":
        att = torch.softmax(q[:, :, -1:].float() @ kk.transpose(-1, -2) * scale, dim=-1)
        return att[0, :, 0].view(Hkv, g, T).sum(1)
    col = torch.zeros(Hq, T, device=q.device)
    A = torch.zeros(T, T, device=q.device) if mode == "prkv" else None
    ar = torch.arange(T, device=q.device)
    for s0 in range(0, T, chunk):
        s1 = min(T, s0 + chunk)
        lg = (q[:, :, s0:s1].float() @ kk.transpose(-1, -2)) * scale
        lg = lg.masked_fill(ar.view(1, T) > ar[s0:s1].view(-1, 1), float("-inf"))
        a = torch.softmax(lg, dim=-1)[0]                      # [Hq, c, T]
        col += a.sum(1)
        if A is not None:
            A[s0:s1] = a.mean(0)
    if mode == "h2o":
        return col.view(Hkv, g, T).sum(1)
    e = torch.zeros(T, device=q.device)
    e[T - window:] = 1.0 / window
    p = e.clone()
    for _ in range(iters):
        p = alpha * e + (1 - alpha) * (A.t() @ p)
    return p.unsqueeze(0).expand(Hkv, -1).contiguous()


def indices_from_scores(score, keep, window=64, sink=4, pool=7):
    """score [Hkv,T] -> sorted idx [Hkv, keep]; observation window and sink always kept."""
    Hkv, T = score.shape
    keep = min(keep, T)
    s = score.clone()
    if pool > 1:
        s = F.avg_pool1d(s.unsqueeze(0), pool, stride=1, padding=pool // 2).squeeze(0)[:, :T]
    s[:, T - min(window, T):] = float("inf")
    s[:, :min(sink, T)] = float("inf")
    return s.topk(keep, dim=-1).indices.sort(dim=-1).values


def entrokv_indices(q, k, keep: int, pool: int = 7, sink: int = 4, alpha: float = 0.3):
    """EntroKV-style head budgets (adapted from the description 'attention entropy -> head budget'; paper not reviewed):
    per KV head compute the normalised entropy of its window-attention distribution over the context; heads with HIGHER
    entropy (diffuse attention) get larger budgets: cap_h = base*Hkv * w_h with w = softmax-free normalisation of entropies,
    blended with a uniform floor alpha. Same padded (idx, cnt) output as adakv_indices."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    Tq = min(Tq, T)
    base = max(1, min(keep, T) - Tq)
    g = Hq // Hkv
    qq = q[:, :, -Tq:].float()
    logits = qq @ k.float().repeat_interleave(g, dim=1).transpose(-1, -2) / math.sqrt(qq.shape[-1])
    pos_q = torch.arange(T - Tq, T, device=q.device).view(Tq, 1)
    mask = torch.arange(T, device=q.device).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean(-1)               # [Hq]
    ent = ent.view(Hkv, g).mean(-1)
    ent = ent / math.log(T)
    score = p.sum(dim=2).view(1, Hkv, g, T).sum(dim=2)[0]
    if pool > 1:
        score = F.avg_pool1d(score.unsqueeze(0), pool, stride=1, padding=pool // 2).squeeze(0)[:, :T]
    score = score[:, :T - Tq].clone()
    score[:, :min(sink, T - Tq)] = float("inf")
    L = score.shape[1]
    if base >= L:
        idx = torch.arange(T, device=q.device).unsqueeze(0).expand(Hkv, -1).contiguous()
        return idx, torch.full((Hkv,), T, device=q.device, dtype=torch.long)
    w = ent / ent.sum()
    cap = ((1 - alpha) * w * Hkv * base + alpha * base).round().long().clamp(1, L)
    order = score.argsort(dim=-1, descending=True)
    Lm = int(cap.max()) + Tq
    idx = torch.zeros(Hkv, Lm, dtype=torch.long, device=q.device)
    for h in range(Hkv):
        idx[h, :cap[h]] = order[h, :cap[h]].sort().values
        idx[h, cap[h]:cap[h] + Tq] = torch.arange(T - Tq, T, device=q.device)
    return idx, cap + Tq

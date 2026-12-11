"""Auto-generated from methods/registry.py::kvzap_r60_kivi2. Do not edit; rebuild with build_submission.py."""
import math
import zlib

import torch
import torch.nn.functional as F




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


import zlib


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





def _lowrank(res2d: torch.Tensor, r: int):
    torch.manual_seed(0)
    U, S, V = torch.svd_lowrank(res2d, q=r, niter=2)
    return (U * S).half(), V.t().contiguous().half()


def kv_encode(x: torch.Tensor, kind: str, bits: int, G: int = 32, R: int = 0, rank: int = 0,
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
        p, s, z = quantize(xr, bits, dim=3)
        shape = xr.shape
    else:                                   # value (and ablation key): groups along channels
        g = min(G, D)
        xr = xq.view(B, H, n_q, D // g, g)
        p, s, z = quantize(xr, bits, dim=4)
        shape = xr.shape
    out.update(p=p, s=s, z=z, shape=tuple(shape), mode=("channel" if kind == "key" and key_mode == "channel" else "token"))
    if rank > 0:
        deq = dequantize(p, s, z, bits, shape).view(B, H, n_q, D)
        res = (xq - deq).permute(0, 2, 1, 3).reshape(n_q, H * D)
        out["A"], out["Bm"] = _lowrank(res, min(rank, n_q, H * D))
    return out


def kv_decode(d: dict) -> torch.Tensor:
    if "raw" in d:
        return d["raw"]
    dt = getattr(torch, d["dtype"])
    if d["n_q"] == 0:
        return d["res"]
    x = dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])
    B, H = d["shape"][0], d["shape"][1]
    D = d["res"].shape[-1]
    x = x.reshape(B, H, d["n_q"], D)
    if "A" in d:
        low = (d["A"].float() @ d["Bm"].float()).view(d["n_q"], H, D).permute(1, 0, 2).unsqueeze(0)
        x = x + low
    return torch.cat([x.to(dt), d["res"]], dim=2)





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





def make_compressor(cfg: dict):
    sel = cfg.get("select")              # None | "streaming" | "snapkv"
    ratio = cfg.get("ratio", 1.0)        # fraction of tokens kept by selection
    pyramid = cfg.get("pyramid", 0.0)    # layer-budget slope alpha (PyramidKV-style), 0 = uniform
    kb, vb = cfg.get("k_bits", 16), cfg.get("v_bits", 16)
    G, R = cfg.get("group", 32), cfg.get("residual", 0)
    rank, key_mode = cfg.get("rank", 0), cfg.get("key_mode", "channel")
    zl = cfg.get("zlib", 0)               # >0: lossless zlib level on packed bytes (domain E)
    mixk = cfg.get("mixk")                # (frac_hi, hi_bits, lo_bits): query-aware key-channel mixed precision (MixKVQ-style)
    think = cfg.get("think", 0.0)         # fraction of K channels pruned (ThinK)
    exact = cfg.get("exact", False)      # True: return only the kept tokens (L < seq_len), no zero-fill

    class KVCompressor:
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            pass

        if sel and sel.startswith("obs_"):
            def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
                if not hasattr(self, "_obs"):
                    self._obs = {}
                with torch.no_grad():
                    if sel == "obs_kvzap":      # KVzap-Linear (NVIDIA): per-KV-head importance = linear(hidden_states)
                        if not hasattr(self, "_kz"):
                            import os
                            import os
                            d_ = os.path.dirname(os.path.abspath(__file__))
                            self._kz = torch.load(os.path.join(d_, "assets.pt") if os.path.exists(os.path.join(d_, "assets.pt"))
                                                  else "methods/kvzap/assets.pt")
                        W, b = self._kz["W"][layer_idx].to(hidden_states.device).float(), self._kz["b"][layer_idx].to(hidden_states.device).float()
                        self._obs[layer_idx] = (hidden_states[0].float() @ W.t() + b).t().cpu()
                    else:
                        self._obs[layer_idx] = obs_scores(sel[4:], queries, keys).cpu()

        def _layer_ratio(self, l, L):
            if not pyramid or L == 1:
                return ratio
            return min(1.0, max(0.02, ratio * (1 + pyramid * (1 - 2 * l / (L - 1)))))

        def compress(self, kv, queries, info):
            L, layers = len(kv), []
            for l, (k, v) in enumerate(kv):
                T = k.shape[2]
                entry = {"T": T}
                if sel:
                    keep = max(1, int(round(T * self._layer_ratio(l, L))))
                    if sel in ("adakv", "entrokv"):
                        idx, cnt = (adakv_indices if sel == "adakv" else entrokv_indices)(queries[l], k, keep)
                        entry["cnt"] = cnt.to(torch.int32)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel.startswith("obs_"):
                        idx = indices_from_scores(self._obs[l].to(k.device), keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "chunkkv":
                        idx = chunkkv_indices(queries[l], k, keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "duo":
                        stream = duo_like_heads(queries[l], k)
                        Tq_ = min(queries[l].shape[2], T)
                        n_loc = min(T, 4 + 124)                       # sink + recent for streaming heads
                        idx = torch.zeros(k.shape[1], T, dtype=torch.long, device=k.device)
                        cnt = torch.full((k.shape[1],), T, device=k.device, dtype=torch.long)
                        ar = torch.arange(T, device=k.device)
                        for h in range(k.shape[1]):
                            if bool(stream[h]):
                                sel_i = torch.cat([ar[:4], ar[T - (n_loc - 4):]])
                                idx[h, :n_loc] = sel_i
                                cnt[h] = n_loc
                            else:
                                idx[h] = ar
                        Lm = int(cnt.max())
                        idx = idx[:, :Lm]
                        entry["cnt"] = cnt.to(torch.int32)
                        entry["idx"] = idx.to(torch.int16)
                    elif sel == "streaming":
                        base = streaming_indices(T, keep)
                        idx = base.unsqueeze(0).expand(k.shape[1], -1).to(k.device)
                        entry["span"] = (int(base[0]), keep)     # contiguous parts; idx rebuilt on decode
                    else:
                        idx = snapkv_indices(queries[l], k, keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    k, v = gather(k, idx), gather(v, idx)
                    if sel in ("adakv", "duo", "entrokv"):     # zero the padding rows (masked out at decompress)
                        padm = (torch.arange(idx.shape[1], device=k.device)[None, :] < cnt[:, None]).view(1, -1, idx.shape[1], 1)
                        k, v = k * padm, v * padm
                if think:
                    ci = think_channels(queries[l], k, think).to(k.device)
                    entry["ci"] = ci.to(torch.uint8)
                    k = torch.gather(k, 3, ci.view(1, *ci.shape)[:, :, None, :].expand(1, -1, k.shape[2], -1))
                if mixk:
                    fh, hb, lb = mixk
                    order = think_channels(queries[l], k, 0.0)           # all channels, we need the ranking
                    D_ = k.shape[3]
                    qn = queries[l].float().norm(dim=2).view(1, k.shape[1], -1, D_).sum(2)[0]
                    sc = qn * k.float().norm(dim=2)[0]
                    nh = max(1, int(round(D_ * fh)))
                    hi_i = sc.topk(nh, dim=-1).indices.sort(dim=-1).values
                    msk = torch.ones(k.shape[1], D_, dtype=torch.bool, device=k.device)
                    msk.scatter_(1, hi_i, False)
                    lo_i = msk.nonzero()[:, 1].view(k.shape[1], D_ - nh)
                    ex = lambda ii: ii.view(1, *ii.shape)[:, :, None, :].expand(1, -1, k.shape[2], -1)
                    entry["hi"], entry["lo"] = hi_i.to(torch.uint8), lo_i.to(torch.uint8)
                    entry["kh"] = kv_encode(torch.gather(k, 3, ex(hi_i)), "key", hb, G, R, rank, key_mode)
                    entry["kl"] = kv_encode(torch.gather(k, 3, ex(lo_i)), "key", lb, G, R, rank, key_mode)
                    entry["v"] = kv_encode(v, "value", vb, G, R, rank)
                    layers.append(entry)
                    continue
                entry["k"] = kv_encode(k, "key", kb, G, R, rank, key_mode)
                entry["v"] = kv_encode(v, "value", vb, G, R, rank)
                layers.append(entry)
            res = {"cfg": 1, "layers": layers, "H": kv[0][0].shape[1]}
            return wrap(res, zl) if zl else res

        def decompress(self, c):
            c = unwrap(c) if zl else c
            out = []
            for e in c["layers"]:
                if "hi" in e:
                    kh, kl, v = kv_decode(e["kh"]), kv_decode(e["kl"]), kv_decode(e["v"])
                    k = kh.new_zeros(kh.shape[0], kh.shape[1], kh.shape[2], 128)
                    ex = lambda ii: ii.long().view(1, *ii.shape)[:, :, None, :].expand(1, -1, kh.shape[2], -1)
                    k.scatter_(3, ex(e["hi"]), kh)
                    k.scatter_(3, ex(e["lo"]), kl)
                    out.append((k, v))
                    continue
                k, v = kv_decode(e["k"]), kv_decode(e["v"])
                if "ci" in e:
                    full = k.new_zeros(k.shape[0], k.shape[1], k.shape[2], 128)
                    full.scatter_(3, e["ci"].long().view(1, *e["ci"].shape)[:, :, None, :].expand(1, -1, k.shape[2], -1), k)
                    k = full
                T = e["T"]
                if sel in ("adakv", "duo", "entrokv"):
                    cnt = e["cnt"].long()
                    m = (torch.arange(k.shape[2], device=k.device)[None, :] < cnt[:, None]).unsqueeze(0)
                    out.append((k, v, m))
                    continue
                if sel:
                    if "idx" in e:
                        idx = e["idx"].long()
                    else:
                        idx = streaming_indices(T, e["span"][1]).unsqueeze(0).expand(c["H"], -1).to(k.device)
                    if not exact:
                        k, v = scatter_zero(k, idx, T), scatter_zero(v, idx, T)
                out.append((k, v))
            return out

    return KVCompressor



_Impl = make_compressor({'group': 32,
 'k_bits': 2,
 'ratio': 0.6,
 'residual': 64,
 'select': 'obs_kvzap',
 'v_bits': 2})


class KVCompressor:
    query_window = 64

    def __init__(self, model=None, tokenizer=None):
        self._impl = _Impl(model, tokenizer)

    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        self._impl.observe_prefill(layer_idx, hidden_states, queries, keys, values)

    def compress(self, kv, queries, info):
        return self._impl.compress(kv, queries, info)

    def decompress(self, compressed):
        return self._impl.decompress(compressed)

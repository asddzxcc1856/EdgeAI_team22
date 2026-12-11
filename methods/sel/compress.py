"""Query-agnostic KV compression: KVzip-style token selection + learned transform coding.

Selection (as methods/recon): the grader compresses the context-only cache and feeds the question afterwards, so
importance must not depend on the question. compress() teacher-forces "repeat the previous context" + context on
top of the full cache; an entry (layer, kv-head, token) is important if reconstruction queries attend to it. The
top KEEP fraction over all layers/heads is kept (per-head bool mask).

Coding: kept K are un-rotated (RoPE removed, positions are known from the mask) and every kept K/V vector is
projected onto a fixed per-(layer, head) basis from assets.pt (PCA in a distortion metric: query energy for K,
W_o^T W_o for V; fitted on generic self-generated calibration text). Per sample, each component gets a mean/std
and an integer bit width from greedy water-filling of a per-vector bit budget; components are quantized with
Gaussian Lloyd-Max levels and bit-packed. decompress(): unpack, inverse transform, re-apply RoPE (no model use).
"""
import math
import os
import time
import zlib

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---- config ----
KEEP = 0.16           # fraction of (layer, kv-head, token) entries kept, besides forced tokens
K_BUDGET = 512
V_BUDGET = 512
LEN_ALPHA = 0.0       # budgets scale by (LEN_REF / S) ** LEN_ALPHA (short contexts are cheap in the pooled ratio)
LEN_REF = 16000
B_MAX = 384
KEEP_ALPHA = 0.0      # keep fractions scale by (LEN_REF / S) ** KEEP_ALPHA, capped at KEEP_MAX in total
KEEP_MAX = 0.5
DENSE_THR = 1.1       # layers whose mean per-head kept fraction exceeds this use DENSE_K/DENSE_V bits per vector
DENSE_K = 128
DENSE_V = 128
REFIT_V = False       # re-solve kept V (ridge LS) so attention outputs of reconstruction queries match the full cache
REFIT_NQ = 1024       # sampled reconstruction positions (x4 query heads per kv head)
REFIT_RIDGE = 1e-3    # ridge weight (relative to mean diag of W^T W), shrinks toward the original V
REFIT_MAXN = 6144     # skip heads keeping more tokens than this (dense heads)
EMP_LB = 99           # components with >= EMP_LB bits use per-sample fitted Lloyd levels (heavy tails), stored fp16
EMP_IT = 10
VM_K = 0.0            # decode-side gain on quantized levels: (1/sqrt(1-D_b))**VM (1 = variance-matching, 0 = MMSE)
VM_V = 0.0
ALLOC_GLOBAL = False  # water-fill bits across all (layer, head) in absolute metric units (cost = vectors stored)
GLOBAL_MAXB = 6
LAYER_CAP = 1.0       # max kept fraction per (layer, head); excess entries of dense heads are dropped
VNORM = 0.0           # importance *= ||v||^VNORM (value-norm aware selection)
ZLIB = False          # zlib the packed code bytes (lossless)
TIERS = None          # e.g. [(0.05, 256, 256), (0.10, 96, 96)]: (fraction of entries, K bits, V bits), most important
                      # first; None = [(KEEP, K_BUDGET, V_BUDGET)]
MAXB = 8
N_RAW = 1             # first tokens stored raw in bf16 (attention sink)
STORE_MEAN = True     # per-sample per-component mean (else 0 = calibration mean)
N_SINK = 4
KEEP_LAST = 16
CHUNK = 2048
SCORE_SUB = 256
N_QCOMP = 1
ASSETS = "assets.pt"
REPEAT_TEXT = "\n\nRepeat the previous context exactly."
REPEAT_TEXT2 = "\n\nRepeat the part of the previous context exactly, starting with"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# ---- selection (methods/sel) ----
SCORER = "single"     # "single": tc one-pass repeat, softmax over the whole cache
                      # "chunk": official KVzip: per-chunk repeat prompts, softmax over sink + own chunk + feed
                      # "chunkg": chunked repeat prompts, softmax over the whole cache (scores kept for own chunk)
CHUNK_SZ = 2000
CHUNK_PREV = 8        # tokens of the previous chunk quoted in the chunk prompt (KVzip)
AGG = "max"           # "max" | "mean" | "mix" (max + AGG_W * mean*T) over reconstruction queries (chunk scorers)
AGG_W = 1.0
KV2_ALPHA = 0.0       # share of the kept budget given to KV2-style scores (KeyDiff-chosen tokens re-fed)
KV2_CHUNK = 4096
KV2_RHO = 0.0         # fraction of tokens per chunk re-fed (0 = KEEP)
SMOOTH_R = 0          # neighbour smoothing radius along tokens (0 = off)
SMOOTH_A = 0.5        # s <- max(s, SMOOTH_A * pool(s))
SMOOTH_MODE = "max"   # "max" | "avg"
BUDGET = "global"     # "global" (top-k over all layers/heads) | "layer" (equal per layer) | "head" (equal per head)
HEAD_W = ""           # file (next to compress.py) with calibrated per-(layer, head) log-multipliers {"logw": [36, 8]}
# ----------------

N_LAYERS, N_KV, N_Q, HD = 36, 8, 32, 128
GRP = N_Q // N_KV


def _lloyd_tables(maxb, dev):
    """Gaussian Lloyd-Max levels/thresholds for 1..maxb bits and distortions D[0..maxb] (D[0] = 1)."""
    x = torch.linspace(-9, 9, 400001, dtype=torch.float64)
    p = torch.exp(-x * x / 2)
    p /= p.sum()
    levels, mids, D = {}, {}, [1.0]
    for b in range(1, maxb + 1):
        n = 1 << b
        lv = torch.linspace(-2.5, 2.5, n, dtype=torch.float64) * (1 + 0.15 * b)
        for _ in range(300 if b < 7 else 120):
            th = (lv[1:] + lv[:-1]) / 2
            idx = torch.bucketize(x, th)
            num = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, p * x)
            den = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, p)
            lv = torch.where(den > 0, num / den.clamp_min(1e-300), lv)
        th = (lv[1:] + lv[:-1]) / 2
        idx = torch.bucketize(x, th)
        D.append(float((p * (x - lv[idx]) ** 2).sum()))
        levels[b] = lv.float().to(dev)
        mids[b] = th.float().to(dev)
    return levels, mids, torch.tensor(D, dtype=torch.float32, device=dev)


def _rope_cs(pos, inv_freq):
    f = pos.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def _rot_half(x):
    return torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1)


def _packbits(codes, b):
    """codes int [M] (< 2**b) -> uint8 [ceil(M*b/8)]"""
    if codes.numel() == 0:
        return torch.zeros(0, dtype=torch.uint8, device=codes.device)
    bits = ((codes.to(torch.int32)[:, None] >> torch.arange(b, device=codes.device, dtype=torch.int32)) & 1).flatten()
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, bits.new_zeros(pad)])
    w = (1 << torch.arange(8, device=codes.device, dtype=torch.int32))
    return (bits.view(-1, 8) * w).sum(1).to(torch.uint8)


def _unpackbits(by, M, b):
    bits = ((by.to(torch.int32)[:, None] >> torch.arange(8, device=by.device, dtype=torch.int32)) & 1).flatten()[:M * b]
    w = (1 << torch.arange(b, device=by.device, dtype=torch.int32))
    return (bits.view(M, b) * w).sum(1)


def _zpack(m):
    """bool [36, 8, S] -> zlib-compressed packed bits (uint8 tensor on cpu)"""
    mb = m.flatten()
    pad = (-mb.numel()) % 8
    mb = torch.cat([mb, mb.new_zeros(pad)]).view(-1, 8).to(torch.int32)
    by = (mb * (1 << torch.arange(8, device=m.device, dtype=torch.int32))).sum(1).to(torch.uint8).cpu()
    return torch.tensor(list(zlib.compress(bytes(by.tolist()), 9)), dtype=torch.uint8)


def _zunpack(z, S, dev):
    by = torch.tensor(list(zlib.decompress(bytes(z.cpu().tolist()))), dtype=torch.uint8, device=dev)
    bits = ((by.to(torch.int32)[:, None] >> torch.arange(8, device=dev, dtype=torch.int32)) & 1).flatten()
    return bits[:N_LAYERS * N_KV * S].view(N_LAYERS, N_KV, S).bool()


def _fit_levels(X, L, iters):
    """X [nc, n] -> (levels [nc, L] sorted, codes [nc, n]) by per-row 1-D Lloyd from quantile init"""
    lv = torch.quantile(X, (torch.arange(L, device=X.device, dtype=torch.float32) + 0.5) / L, dim=1).T.contiguous()
    for _ in range(iters):
        th = (lv[:, 1:] + lv[:, :-1]) / 2
        idx = torch.searchsorted(th, X)
        sm = torch.zeros_like(lv).scatter_add_(1, idx, X)
        ct = torch.zeros_like(lv).scatter_add_(1, idx, torch.ones_like(X))
        lv = torch.where(ct > 0, sm / ct.clamp_min(1), lv)
        lv = lv.sort(1).values
    th = (lv[:, 1:] + lv[:, :-1]) / 2
    return lv, torch.searchsorted(th, X)


def _nbytes(M, b):
    return (M * b + 7) // 8


def _rank_within(s, dims):
    """-> rank-based score: entries ordered within the given dims (1 = best), returned as -rank/n (higher = better)"""
    sh = s.shape
    if dims == "layer":
        x = s.reshape(sh[0], -1)
    else:  # head
        x = s.reshape(sh[0] * sh[1], -1)
    order = torch.argsort(x, dim=-1, descending=True)
    rk = torch.empty_like(order)
    rk.scatter_(-1, order, torch.arange(x.shape[-1], device=s.device).expand_as(order))
    return (-(rk.float() + 1) / x.shape[-1]).reshape(sh)


def combine_scores(raw, cfg, S, keep_frac, nforced_tok):
    """raw: dict of score tensors [36, 8, S] (finite); cfg: selection config dict.
    -> final score [36, 8, S] (finite; forced tokens are handled by the caller)."""
    scorer = cfg.get("SCORER", "single")
    agg = cfg.get("AGG", "max")
    if scorer.startswith("union:"):
        # max over global percentile ranks of several raw scores, e.g. "union:single,chunk_sum"
        s = None
        for key in scorer[6:].split(","):
            x = raw[key].float().flatten()
            rk = torch.empty_like(x)
            rk[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=torch.float32) / x.numel()
            s = rk if s is None else torch.maximum(s, rk)
        s = s.view(raw[scorer[6:].split(",")[0]].shape) + 1e-6
    elif scorer == "single":
        s = raw["single"] if agg == "max" else raw["single_sum"]
    else:
        key = "chunk" if scorer == "chunk" else "chunkg"
        if agg == "max":
            s = raw[key + "_max"]
        elif agg == "mean":
            s = raw[key + "_sum"]
        else:
            s = raw[key + "_max"] + cfg.get("AGG_W", 1.0) * raw[key + "_sum"] / max(1.0, float(cfg.get("CHUNK_SZ", 2000)))
    s = s.float()
    if "head_logw" in raw:
        s = s / s.max().clamp_min(1e-30) * raw["head_logw"].to(s.device).exp()[..., None]
    r = int(cfg.get("SMOOTH_R", 0))
    if r > 0:
        x = s.reshape(-1, 1, S)
        if cfg.get("SMOOTH_MODE", "max") == "max":
            p = torch.nn.functional.max_pool1d(x, 2 * r + 1, stride=1, padding=r)
        else:
            p = torch.nn.functional.avg_pool1d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)
        s = torch.maximum(s, cfg.get("SMOOTH_A", 0.5) * p.reshape(s.shape))
    bud = cfg.get("BUDGET", "global")
    if bud != "global":
        s = _rank_within(s, bud) + 2.0          # in (1, 2]
    else:
        s = s / s.max().clamp_min(1e-30) + 1.0    # in [1, 2]
    alpha = float(cfg.get("KV2_ALPHA", 0.0))
    if alpha > 0 and "kv2" in raw:
        nfree = s.numel() - nforced_tok * N_LAYERS * N_KV
        k_main = int(round((1 - alpha) * keep_frac * nfree)) + nforced_tok * N_LAYERS * N_KV
        k_kv2 = int(round(alpha * keep_frac * nfree))
        flat = s.flatten()
        main = torch.zeros_like(flat, dtype=torch.bool)
        if k_main > 0:
            main[flat.topk(k_main).indices] = True
        s2 = raw["kv2"].float().flatten().masked_fill(main, -1.0)
        pick = torch.zeros_like(main)
        if k_kv2 > 0:
            pick[s2.topk(k_kv2).indices] = True
        flat = torch.where(main, flat + 4.0, torch.where(pick, flat + 2.0, flat))
        s = flat.view_as(s)
    return s


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.last_stats = None
        dev = next(model.parameters()).device if model is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ASSETS)
        if not os.path.exists(path):
            path = os.environ.get("TC_ASSETS", path)
        a = torch.load(path, map_location=dev)
        self.F = {"k": a["Fk"].float(), "v": a["Fv"].float()}            # [36, 8, 128, 128]: y = F (x - mu)
        self.G = {t: torch.linalg.inv(self.F[t].double()).float() for t in "kv"}
        self.mu = {"k": a["mk"].float(), "v": a["mv"].float()}           # [36, 8, 128]
        theta = float(getattr(getattr(model, "config", None), "rope_theta", 1000000.0))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD))
        self.lv, self.mid, self.D = _lloyd_tables(MAXB, dev)
        if HEAD_W:
            self.head_logw = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), HEAD_W),
                                        map_location=dev)["logw"].float()
        self.gain = (self.D[:-1] - self.D[1:])                            # [MAXB] gain of the (b+1)-th bit

    @torch.no_grad()
    def _score(self, kv, feed, S):
        """Teacher-force `feed` (token ids) at positions S.. on top of the full cache, layer by layer.
        Returns smax [36, 8, S] (max attention prob that scoring queries of the kv-head's group put on each cached
        token) and Qc[li] [n, 32, 128] (a sample of the feed queries, for the compensation fit)."""
        mdl = self.model.model
        dev = kv[0][0].device
        T = len(feed)
        feed_t = torch.tensor(feed, device=dev)
        H = mdl.embed_tokens(feed_t[None])                                    # [1, T, 4096]
        cos, sin = mdl.rotary_emb(H, torch.arange(S, S + T, device=dev)[None])
        smax = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        self.last_ssum = ssum = torch.zeros(N_LAYERS, N_KV, S, device=dev) if getattr(self, "want_sum", False) else None
        qpick = torch.linspace(0, T - 1, min(N_QCOMP, T), device=dev).long()
        Qc = []
        for li, layer in enumerate(mdl.layers):
            att = layer.self_attn
            Kc, Vc = kv[li][0], kv[li][1]                                     # [1, 8, S, 128]
            Kn = torch.empty(1, N_KV, T, HD, dtype=torch.bfloat16, device=dev)
            Vn = torch.empty_like(Kn)
            Qcl = torch.empty(len(qpick), N_Q, HD, device=dev)
            outs = []
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                x = layer.input_layernorm(H[:, c0:c1])
                c = c1 - c0
                q = att.q_norm(att.q_proj(x).view(1, c, N_Q, HD)).transpose(1, 2)
                k = att.k_norm(att.k_proj(x).view(1, c, N_KV, HD)).transpose(1, 2)
                v = att.v_proj(x).view(1, c, N_KV, HD).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos[:, c0:c1], sin[:, c0:c1])
                Kn[:, :, c0:c1] = k
                Vn[:, :, c0:c1] = v
                inq = (qpick >= c0) & (qpick < c1)
                if inq.any():
                    Qcl[inq] = q[0][:, qpick[inq] - c0].transpose(0, 1).float()
                # attention over [context cache | reconstruction tokens so far], in query blocks; the same bf16
                # probabilities give the layer output and the importance scores (every query counts)
                Ka = torch.cat([Kc[0], Kn[0, :, :c1]], 1)                     # [8, S + c1, 128]
                Va = torch.cat([Vc[0], Vn[0, :, :c1]], 1)
                for s0 in range(0, c, SCORE_SUB):
                    s1 = min(c, s0 + SCORE_SUB)
                    ns = s1 - s0
                    qs = q[0][:, s0:s1].reshape(N_KV, GRP * ns, HD)
                    hi = c0 + s1                                              # keys of new tokens visible: < hi
                    lg = torch.matmul(qs, Ka[:, :S + hi].transpose(1, 2))
                    lg.mul_(att.scaling)
                    causal = torch.arange(hi, device=dev)[None, :] > torch.arange(c0 + s0, c0 + s1, device=dev)[:, None]
                    lg[:, :, S:].masked_fill_(causal.repeat(GRP, 1)[None], float("-inf"))
                    pr = torch.softmax(lg, -1)
                    del lg
                    torch.maximum(smax[li], pr[:, :, :S].amax(1).float(), out=smax[li])
                    if ssum is not None:
                        ssum[li] += pr[:, :, :S].float().sum(1)
                    o = torch.matmul(pr, Va[:, :S + hi])
                    del pr
                    outs.append(att.o_proj(o.view(N_KV, GRP, ns, HD).permute(2, 0, 1, 3).reshape(1, ns, N_Q * HD)))
                del Ka, Va
            Qc.append(Qcl)
            H = H + torch.cat(outs, 1)
            del outs, Kn, Vn
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                H[:, c0:c1] = H[:, c0:c1] + layer.mlp(layer.post_attention_layernorm(H[:, c0:c1]))
        return smax, Qc

    @torch.no_grad()
    def _tf(self, kv, feed, S, scorer):
        """Teacher-force `feed` at positions S.. on top of the full cache (no cache update). Every layer calls
        scorer(li, q [32, T, 128] post-RoPE, Ka [8, S + T, 128] cache + feed keys, scaling)."""
        mdl = self.model.model
        dev = kv[0][0].device
        T = len(feed)
        H = mdl.embed_tokens(torch.tensor(feed, device=dev)[None])
        cos, sin = mdl.rotary_emb(H, torch.arange(S, S + T, device=dev)[None])
        mask = torch.ones(T, S + T, dtype=torch.bool, device=dev)
        mask[:, S:] = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        for li, layer in enumerate(mdl.layers):
            att = layer.self_attn
            x = layer.input_layernorm(H)
            q = att.q_norm(att.q_proj(x).view(1, T, N_Q, HD)).transpose(1, 2)
            k = att.k_norm(att.k_proj(x).view(1, T, N_KV, HD)).transpose(1, 2)
            v = att.v_proj(x).view(1, T, N_KV, HD).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            Ka = torch.cat([kv[li][0], k], 2)
            Va = torch.cat([kv[li][1], v], 2)
            Kr = Ka.repeat_interleave(GRP, 1)
            Vr = Va.repeat_interleave(GRP, 1)
            o = torch.empty_like(q)
            for s0 in range(0, T, 512):       # query blocks bound the memory of the masked (mem-efficient) kernel
                s1 = min(T, s0 + 512)
                o[:, :, s0:s1] = torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, s0:s1], Kr, Vr, attn_mask=mask[None, None, s0:s1], scale=att.scaling)
            del Kr, Vr
            scorer(li, q[0], Ka[0], att.scaling)
            del Ka, Va
            H = H + att.o_proj(o.transpose(1, 2).reshape(1, T, N_Q * HD))
            H = H + layer.mlp(layer.post_attention_layernorm(H))

    @torch.no_grad()
    def _score_chunks(self, kv, ids, start, S, want_local=True, want_global=False):
        """Official-KVzip-style chunked reconstruction. Returns dict of [36, 8, S] scores:
        chunk_max / chunk_sum (softmax over sink + own chunk + feed) and chunkg_max / chunkg_sum (softmax over the
        whole cache), each only for the chunk's own tokens."""
        dev = kv[0][0].device
        out = {}
        if want_local:
            out["chunk_max"] = torch.zeros(N_LAYERS, N_KV, S, device=dev)
            out["chunk_sum"] = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        if want_global:
            out["chunkg_max"] = torch.zeros(N_LAYERS, N_KV, S, device=dev)
            out["chunkg_sum"] = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        suf = self.tok(SUFFIX, add_special_tokens=False)["input_ids"]
        p1 = self.tok(REPEAT_TEXT, add_special_tokens=False)["input_ids"]
        p2 = self.tok(REPEAT_TEXT2, add_special_tokens=False)["input_ids"]
        ns = start
        bounds = list(range(start, S, CHUNK_SZ)) + [S]
        for i in range(len(bounds) - 1):
            c0, c1 = bounds[i], bounds[i + 1]
            pre = p1 if i == 0 else p2 + ids[max(start, c0 - CHUNK_PREV):c0]
            feed = pre + suf + ids[c0:c1]
            T = len(feed)
            nc = c1 - c0

            def scorer(li, q, Ka, scaling, c0=c0, c1=c1, nc=nc, T=T):
                Kl = torch.cat([Ka[:, :ns], Ka[:, c0:c1], Ka[:, S:]], 1) if want_local else None
                for s0 in range(0, T, SCORE_SUB):
                    s1 = min(T, s0 + SCORE_SUB)
                    m = s1 - s0
                    qs = q[:, s0:s1].reshape(N_KV, GRP * m, HD)
                    causal = (torch.arange(T, device=dev)[None, :] >
                              (s0 + torch.arange(m, device=dev)).repeat(GRP)[:, None])[None]
                    if want_local:
                        lg = torch.matmul(qs, Kl.transpose(1, 2)).float().mul_(scaling)
                        lg[:, :, ns + nc:].masked_fill_(causal, float("-inf"))
                        pr = torch.softmax(lg, -1)[:, :, ns:ns + nc]
                        del lg
                        torch.maximum(out["chunk_max"][li, :, c0:c1], pr.amax(1), out=out["chunk_max"][li, :, c0:c1])
                        out["chunk_sum"][li, :, c0:c1] += pr.sum(1)
                        del pr
                    if want_global:
                        lg = torch.matmul(qs, Ka.transpose(1, 2)).float().mul_(scaling)
                        lg[:, :, S:].masked_fill_(causal, float("-inf"))
                        pr = torch.softmax(lg, -1)[:, :, c0:c1]
                        del lg
                        torch.maximum(out["chunkg_max"][li, :, c0:c1], pr.amax(1), out=out["chunkg_max"][li, :, c0:c1])
                        out["chunkg_sum"][li, :, c0:c1] += pr.sum(1)
                        del pr

            self._tf(kv, feed, S, scorer)
        return out

    @torch.no_grad()
    def _score_kv2(self, kv, ids, start, S, rho):
        """KV2-style: KeyDiff proxy (avg over layers/heads) picks rho of each chunk's tokens; they are re-fed after
        the cache (positions S..) and every cached token of the chunk is scored by the max attention it receives."""
        dev = kv[0][0].device
        p = torch.zeros(S, device=dev)
        for li in range(N_LAYERS):
            K = kv[li][0][0].float()                                         # [8, S, 128]
            anchor = K[:, start:].mean(1, keepdim=True)
            p += -torch.nn.functional.cosine_similarity(K, anchor, dim=-1).mean(0)
        s2 = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        bounds = list(range(start, S, KV2_CHUNK)) + [S]
        for i in range(len(bounds) - 1):
            c0, c1 = bounds[i], bounds[i + 1]
            nq = max(1, int(rho * (c1 - c0)))
            pos = torch.topk(p[c0:c1], min(nq, c1 - c0)).indices.sort().values + c0
            feed = [ids[j] for j in pos.tolist()]
            T = len(feed)

            def scorer(li, q, Ka, scaling, c0=c0, c1=c1, T=T):
                for s0 in range(0, T, SCORE_SUB):
                    s1 = min(T, s0 + SCORE_SUB)
                    m = s1 - s0
                    qs = q[:, s0:s1].reshape(N_KV, GRP * m, HD)
                    causal = (torch.arange(T, device=dev)[None, :] >
                              (s0 + torch.arange(m, device=dev)).repeat(GRP)[:, None])[None]
                    lg = torch.matmul(qs, Ka.transpose(1, 2)).float().mul_(scaling)
                    lg[:, :, S:].masked_fill_(causal, float("-inf"))
                    pr = torch.softmax(lg, -1)[:, :, c0:c1]
                    del lg
                    torch.maximum(s2[li, :, c0:c1], pr.amax(1), out=s2[li, :, c0:c1])
                    del pr

            self._tf(kv, feed, S, scorer)
        return s2

    def _cfg(self):
        g = globals()
        return {k: g[k] for k in ("SCORER", "CHUNK_SZ", "AGG", "AGG_W", "KV2_ALPHA", "SMOOTH_R", "SMOOTH_A",
                                  "SMOOTH_MODE", "BUDGET")}

    @torch.no_grad()
    def raw_scores(self, kv, ids, start, S, need):
        """need: set of {"single", "chunk", "chunkg", "kv2"} -> dict of raw score tensors"""
        raw = {}
        if "single" in need:
            rep = self.tok(REPEAT_TEXT + SUFFIX, add_special_tokens=False)["input_ids"]
            self.want_sum = "single_sum" in need or AGG != "max"
            raw["single"], _ = self._score(kv, rep + ids[start:], S)
            if self.last_ssum is not None:
                raw["single_sum"] = self.last_ssum
                self.last_ssum = None
        if "chunk" in need or "chunkg" in need:
            raw.update(self._score_chunks(kv, ids, start, S, "chunk" in need, "chunkg" in need))
        if "kv2" in need:
            raw["kv2"] = self._score_kv2(kv, ids, start, S, KV2_RHO or KEEP)
        if HEAD_W:
            raw["head_logw"] = self.head_logw
        return raw

    @torch.no_grad()
    def _refit_v(self, kv, Qc, keep):
        """In place: for each (layer, kv-head), V[kept] = argmin ||softmax(Q K_I^T) V_I - softmax(Q K^T) V||^2
        + lam ||V_I - V_I^orig||^2 over sampled reconstruction queries Q (context keys only)."""
        scale = HD ** -0.5
        nfit = 0
        for li in range(N_LAYERS):
            Ql = Qc[li]                                                       # [n, 32, 128] fp32
            for h in range(N_KV):
                I = torch.nonzero(keep[li, h]).flatten()
                nI = I.numel()
                if nI == 0 or nI > REFIT_MAXN:
                    continue
                Q = Ql[:, h * GRP:(h + 1) * GRP].reshape(-1, HD)
                K = kv[li][0][0, h].float()
                V = kv[li][1][0, h].float()
                lg = (Q @ K.T) * scale                                        # [nq, S]
                O = torch.softmax(lg, -1) @ V                                 # full-cache outputs
                W = torch.softmax(lg[:, I], -1)                               # [nq, nI]
                del lg
                A = W.T @ W
                lam = REFIT_RIDGE * float(A.diagonal().mean())
                A.diagonal().add_(lam)
                VI = V[I]
                rhs = W.T @ O + lam * VI
                try:
                    L = torch.linalg.cholesky(A)
                    Vn = torch.cholesky_solve(rhs, L)
                except RuntimeError:
                    continue
                kv[li][1][0, h, I] = Vn.to(kv[li][1].dtype)
                nfit += 1
                del W, A, O, rhs, Vn
        return nfit

    # ------------------------------------------------------------------ coding helpers
    def _alloc(self, var, budget):
        """var [36, 8, 128] -> integer bits [36, 8, 128], sum = budget (int or per-layer list) per head (water-filling)."""
        g = var[..., None] * self.gain                                    # [36, 8, 128, MAXB]
        flat = g.flatten(2)
        bl = budget if isinstance(budget, (list, tuple)) else [budget] * N_LAYERS
        sel = torch.zeros_like(flat, dtype=torch.bool)
        for li in range(N_LAYERS):
            idx = flat[li].topk(min(int(bl[li]), flat.shape[-1]), dim=-1).indices
            sel[li].scatter_(-1, idx, True)
        return sel.view_as(g).sum(-1).to(torch.uint8)

    def _alloc_global(self, var, n, budget):
        """var [36, 8, 128], n [36, 8] vectors per head -> bits [36, 8, 128]; total bits = budget * sum(n)."""
        g = (var[..., None] * self.gain[:GLOBAL_MAXB]).flatten()           # [36*8*128*MAXB] distortion drop per vector
        cost = n.float()[..., None, None].expand(*var.shape, GLOBAL_MAXB).flatten()
        g = torch.where(cost > 0, g, torch.full_like(g, -1.0))
        order = torch.argsort(g, descending=True)
        cum = torch.cumsum(cost[order], 0)
        take = order[cum <= float(budget) * float(n.sum())]
        sel = torch.zeros_like(g, dtype=torch.bool)
        sel[take] = True
        return sel.view(*var.shape, GLOBAL_MAXB).sum(-1).to(torch.uint8)

    def _encode(self, getX, which, keep_tc, budget):
        """getX(li) -> [8, S, 128] fp32 (pre-RoPE K or V); keep_tc [36, 8, S] -> dict"""
        dev = keep_tc.device
        mean = torch.zeros(N_LAYERS, N_KV, HD, device=dev)
        var = torch.zeros_like(mean)
        for li in range(N_LAYERS):
            Y = torch.matmul(getX(li) - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))   # [8, S, 128]
            m = keep_tc[li][..., None].float()
            n = m.sum(1).clamp_min(1)
            mu = (Y * m).sum(1) / n if STORE_MEAN else torch.zeros_like(mean[li])
            var[li] = (((Y - mu[:, None]) ** 2) * m).sum(1) / n
            mean[li] = mu
        mean16 = mean.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        if ALLOC_GLOBAL:
            b0 = budget if not isinstance(budget, (list, tuple)) else sum(budget) / len(budget)
            bits = self._alloc_global(sd16.float() ** 2, keep_tc.sum(-1), b0)
        else:
            bits = self._alloc(sd16.float() ** 2, budget)
        chunks, elv = [], []
        for li in range(N_LAYERS):
            Y = torch.matmul(getX(li) - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
            Z = (Y - mean16[li].float()[:, None]) / sd16[li].float()[:, None]
            del Y
            for b in range(1, MAXB + 1):
                cm = bits[li] == b                                        # [8, 128]
                if not bool(cm.any()):
                    continue
                if b >= EMP_LB:
                    qs = []
                    for h in range(N_KV):
                        tk = keep_tc[li][h]
                        if not bool(cm[h].any()) or not bool(tk.any()):
                            continue
                        X = Z[h][tk][:, cm[h]].T.contiguous()                    # [nc, n]
                        lv, q = _fit_levels(X, 1 << b, EMP_IT)
                        elv.append(lv.flatten().half())
                        qs.append(q.T.flatten())                                  # (token, comp) order as Z[sel]
                    chunks.append(_packbits(torch.cat(qs), b))
                    continue
                sel = keep_tc[li][:, :, None] & cm[:, None, :]
                q = torch.bucketize(Z[sel], self.mid[b])
                chunks.append(_packbits(q, b))
        data = torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.uint8, device=dev)
        if ZLIB:
            data = torch.tensor(list(zlib.compress(bytes(data.cpu().tolist()), 9)), dtype=torch.uint8)
        out = {"m": mean16 if STORE_MEAN else None, "s": sd16, "b": bits, "d": data}
        if elv:
            out["e"] = torch.cat(elv)
        return out

    def _decode_layer(self, enc, which, keep_tc, li, off):
        """-> (X [8, S, 128] fp32, new offset)"""
        dev = keep_tc.device
        S = keep_tc.shape[-1]
        bits = enc["b"]
        data = enc["d"]
        if data.device.type == "cpu":        # zlib-compressed (decoded once per tier, cached on the dict)
            if "_raw" not in enc:
                enc["_raw"] = torch.tensor(list(zlib.decompress(bytes(data.tolist()))), dtype=torch.uint8, device=dev)
            data = enc["_raw"]
        Z = torch.zeros(N_KV, S, HD, device=dev)
        for b in range(1, MAXB + 1):
            cm = bits[li] == b
            if not bool(cm.any()):
                continue
            sel = keep_tc[li][:, :, None] & cm[:, None, :]
            M = int(sel.sum())
            nb = _nbytes(M, b)
            q = _unpackbits(data[off:off + nb], M, b)
            off += nb
            if b >= EMP_LB:
                vals, qo = [], 0
                for h in range(N_KV):
                    n, nc = int(keep_tc[li][h].sum()), int(cm[h].sum())
                    if not n or not nc:
                        continue
                    L = 1 << b
                    eo = enc.setdefault("_eo", 0)
                    lv = enc["e"][eo:eo + nc * L].float().view(nc, L)
                    enc["_eo"] = eo + nc * L
                    qh = q[qo:qo + n * nc].long().view(n, nc)
                    qo += n * nc
                    vals.append(lv.gather(1, qh.T).T.flatten())
                Z[sel] = torch.cat(vals)
                continue
            vm = VM_K if which == "k" else VM_V
            g = (1.0 / math.sqrt(1.0 - self.D[b].item())) ** vm if vm else 1.0
            Z[sel] = self.lv[b][q.long()] * g
        mean = enc["m"][li].float() if enc["m"] is not None else torch.zeros(N_KV, HD, device=dev)
        Y = Z * enc["s"][li].float()[:, None] + mean[:, None]
        X = torch.matmul(Y, self.G[which][li].transpose(1, 2)) + self.mu[which][li][:, None]
        return X, off

    # ------------------------------------------------------------------ compress
    @torch.no_grad()
    def compress(self, kv, queries, info):
        S = kv[0][0].shape[2]
        dev = kv[0][0].device
        ids = [int(x) for x in info["input_ids"][0][:S]]
        start = 3 if ids and ids[0] == 151644 else 0     # skip "<|im_start|>user\n"
        rep = self.tok(REPEAT_TEXT + SUFFIX, add_special_tokens=False)["input_ids"]
        torch.cuda.synchronize()
        t0 = time.time()
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:N_SINK] = True
        forced[max(0, S - KEEP_LAST):] = True
        global N_QCOMP
        nq0 = N_QCOMP
        if REFIT_V:
            N_QCOMP = REFIT_NQ
        try:
            if REFIT_V:
                smax, Qc = self._score(kv, rep + ids[start:], S)
            else:
                if SCORER.startswith("union:"):
                    need = set()
                    for key in SCORER[6:].split(","):
                        need |= {"single_sum": {"single", "single_sum"}}.get(key, {key.split("_")[0]})
                else:
                    need = {SCORER}
                    if SCORER == "single" and AGG != "max":
                        need.add("single_sum")
                if KV2_ALPHA > 0:
                    need.add("kv2")
                raw = self.raw_scores(kv, ids, start, S, need)
                smax = combine_scores(raw, self._cfg(), S, sum(t[0] for t in (TIERS or [(KEEP,)])),
                                      int(forced.sum()))
                del raw
                Qc = None
        finally:
            N_QCOMP = nq0
        torch.cuda.synchronize()
        t1 = time.time()
        if VNORM:
            vn = torch.stack([kv[li][1][0].float().norm(dim=-1) for li in range(N_LAYERS)])   # [36, 8, S]
            smax = smax * vn.pow(VNORM)
        s = smax.masked_fill(forced, float("inf"))
        nfree = N_LAYERS * N_KV * max(0, S - int(forced.sum()))
        nforced = int(forced.sum()) * N_LAYERS * N_KV
        tiers = TIERS or [(KEEP, K_BUDGET, V_BUDGET)]
        sc = (LEN_REF / S) ** LEN_ALPHA if LEN_ALPHA else 1.0
        tiers = [(f, min(B_MAX, int(round(kb * sc))), min(B_MAX, int(round(vb * sc)))) for f, kb, vb in tiers]
        if KEEP_ALPHA:
            fs = min((LEN_REF / S) ** KEEP_ALPHA, KEEP_MAX / sum(t[0] for t in tiers))
            tiers = [(f * max(fs, 1.0), kb, vb) for f, kb, vb in tiers]
        flat = s.flatten()
        ktot = min(flat.numel(), int(round(sum(t[0] for t in tiers) * nfree)) + nforced)
        top = flat.topk(max(1, ktot)).values
        nraw = min(N_RAW, S)
        nfit = 0
        if REFIT_V:
            nfit = self._refit_v(kv, Qc, s >= top[ktot - 1])
        del Qc
        cos, sin = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        prev = torch.zeros_like(s, dtype=torch.bool)
        cum = 0.0
        ek, ev, masks = [], [], []
        for ti, (fr, kb, vb) in enumerate(tiers):
            cum += fr
            k = min(ktot, int(round(cum * nfree)) + nforced)
            m = (s >= top[k - 1]) & ~prev
            if LAYER_CAP < 1.0:
                cap = max(1, int(LAYER_CAP * S))
                over = (m | prev).sum(-1) > cap                                  # [36, 8]
                if bool(over.any()):
                    kth = s.topk(cap, dim=-1).values[..., -1:]                    # per-head cap threshold
                    m = m & ~(over[..., None] & (s < kth))
            prev = prev | m
            mt = m.clone()
            mt[..., :nraw] = False
            dens = (s >= top[ktot - 1]).float().mean((1, 2)).tolist()           # per-layer kept fraction
            kbl = [DENSE_K if d > DENSE_THR else kb for d in dens]
            vbl = [DENSE_V if d > DENSE_THR else vb for d in dens]
            ek.append(self._encode(lambda li: kv[li][0][0].float() * cos - _rot_half(kv[li][0][0].float()) * sin, "k", mt, kbl))
            ev.append(self._encode(lambda li: kv[li][1][0].float(), "v", mt, vbl))
            masks.append(_zpack(m))
        keep = prev
        out = {"S": S, "nraw": nraw, "masks": masks,
               "kr": torch.stack([kv[li][0][0, :, :nraw] for li in range(N_LAYERS)]),
               "vr": torch.stack([kv[li][1][0, :, :nraw] for li in range(N_LAYERS)]),
               "k": ek, "v": ev}
        torch.cuda.synchronize()
        self.last_stats = dict(kept_frac=round(float(keep.float().mean()), 4), nfit=nfit, t_score=round(t1 - t0, 2),
                               t_quant=round(time.time() - t1, 2))
        return out

    @torch.no_grad()
    def decompress(self, c):
        S, nraw = int(c["S"]), int(c["nraw"])
        dev = c["kr"].device
        masks = [_zunpack(z, S, dev) for z in c["masks"]]
        keep = torch.zeros_like(masks[0])
        for m in masks:
            keep |= m
        mts = []
        for m in masks:
            mt = m.clone()
            mt[..., :nraw] = False
            mts.append(mt)
        offs = [[0, 0] for _ in masks]
        for e in list(c["k"]) + list(c["v"]):
            e.pop("_eo", None)
        cos, sin = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        cnt = keep.sum(-1)                                                   # [36, 8]
        out = []
        for li in range(N_LAYERS):
            Kp = torch.zeros(N_KV, S, HD, device=dev)
            V = torch.zeros(N_KV, S, HD, device=dev)
            for ti, mt in enumerate(mts):
                x, offs[ti][0] = self._decode_layer(c["k"][ti], "k", mt, li, offs[ti][0])
                Kp = torch.where(mt[li][..., None], x, Kp)
                x, offs[ti][1] = self._decode_layer(c["v"][ti], "v", mt, li, offs[ti][1])
                V = torch.where(mt[li][..., None], x, V)
                del x
            K = Kp * cos + _rot_half(Kp) * sin
            del Kp
            K[:, :nraw] = c["kr"][li].float()
            V[:, :nraw] = c["vr"][li].float()
            L = max(int(cnt[li].max()), 1)
            order = torch.argsort((~keep[li]).to(torch.int8), dim=-1, stable=True)[:, :L]   # kept positions first
            Kc = torch.gather(K, 1, order[..., None].expand(-1, -1, HD))
            Vc = torch.gather(V, 1, order[..., None].expand(-1, -1, HD))
            del K, V
            M = torch.arange(L, device=dev)[None, :] < cnt[li][:, None]
            Kc[~M] = 0
            Vc[~M] = 0
            if bool(M.all()):
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16)))
            else:
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16), M[None]))
        return out

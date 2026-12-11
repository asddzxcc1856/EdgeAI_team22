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
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---- config ----
KEEP = 0.13           # fraction of (layer, kv-head, token) entries kept, besides forced tokens
K_BUDGET = 192        # bits per kept K vector (128 dims)
V_BUDGET = 192        # bits per kept V vector
LEN_ALPHA = 0.0       # budgets scale by (LEN_REF / S) ** LEN_ALPHA (short contexts are cheap in the pooled ratio)
LEN_REF = 16000
B_MAX = 384
KEEP_ALPHA = 0.0      # keep fractions scale by (LEN_REF / S) ** KEEP_ALPHA, capped at KEEP_MAX in total
KEEP_MAX = 0.5
DENSE_THR = 1.1       # layers whose mean per-head kept fraction exceeds this use DENSE_K/DENSE_V bits per vector
DENSE_K = 128
DENSE_V = 128
AM = False            # attention-matching compaction: optimize kept K/V entries (per head) so attention outputs and
AM_NQ = 2048          #   log-mass over probe queries match the full cache; probe queries = reconstruction queries
AM_IT = 100           #   re-rotated to generation positions S..S+AM_POSJIT
AM_LR = 0.02          # Adam lr in units of the head's K/V std
AM_LAM = 1.0          # weight of the log-mass (logsumexp) term
AM_POSJIT = 256
AM_MAXT = 1024        # heads keeping more entries than this are not optimized (dense heads; speed)
AM_SELFQ = 0          # also use the last AM_SELFQ prefill queries (grader-provided `queries`, natural reading) as probes
SELFQ_GEN = 0         # self-study: greedily generate this many tokens of likely questions+answers about the context,
SELFQ_W = 0.0         #   use their queries as AM probes; selection score s = max(s, SELFQ_W * their max-attention)
SELFQ_TEXT = ("\n\nBefore anything else, write 6 short questions a reader might be asked about specific details of the text "
              "above (names, numbers, facts, frequent items), each followed by its answer.")
AM_QAT = False        # quantization-aware AM (straight-through through the tc quantizer)
AM_KEYS = True        # optimize keys (else values only)
REFIT_V = False       # re-solve kept V (ridge LS) so attention outputs of reconstruction queries match the full cache
REFIT_NQ = 1024       # sampled reconstruction positions (x4 query heads per kv head)
REFIT_RIDGE = 1e-3    # ridge weight (relative to mean diag of W^T W), shrinks toward the original V
REFIT_MAXN = 6144     # skip heads keeping more tokens than this (dense heads)
MASS_DUP = False      # repeat each kept entry m_h times at decode (m_h ~ 1/kept attention mass of head h) so the
MASS_MAX = 4          #   compressed context keeps its attention share vs the exact question/generated tokens
MASS_POW = 1.0        # m_h = round((1/mass_h) ** MASS_POW)
EMP_LB = 99           # components with >= EMP_LB bits use per-sample fitted Lloyd levels (heavy tails), stored fp16
EMP_IT = 10
VM_K = 0.0            # decode-side gain on quantized levels: (1/sqrt(1-D_b))**VM (1 = variance-matching, 0 = MMSE)
VM_V = 0.0
ALLOC_GLOBAL = False  # water-fill bits across all (layer, head) in absolute metric units (cost = vectors stored)
GLOBAL_MAXB = 6
LAYER_CAP = 1.0       # max kept fraction per (layer, head); excess entries of dense heads are dropped
LAYER_SHARED = False  # token selection shared by all kv-heads of a layer (score = max over heads)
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
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SCORER = "kvzip"      # "kvzip": one repeat pass over the whole context, softmax over the whole cache (default)
                      # "chunk": official-KVzip chunking (methods/sel): per-chunk repeat prompts, scoring softmax over
                      #   sink + own chunk + feed; AM/REFIT probe queries are sampled from the chunk passes
CHUNK_SZ = 2000       # chunk scorer: context tokens per chunk
CHUNK_PREV = 8        # chunk scorer: tokens of the previous chunk quoted in the chunk prompt
AGG = "max"           # chunk scorer: "max" | "mean" (sum) of attention over reconstruction queries
REPEAT_TEXT2 = "\n\nRepeat the part of the previous context exactly, starting with"
# (sel__chmeans64 = SCORER "chunk", AGG "mean", N_SINK 64)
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


class KVCompressor:
    query_window = AM_SELFQ if (AM and AM_SELFQ) else 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.last_stats = None
        self._lnv = torch.zeros(1)
        dev = next(model.parameters()).device if model is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ASSETS)
        if not os.path.exists(path):
            path = os.environ.get("TC_ASSETS", path)
        a = torch.load(path, map_location=dev)
        self.F = {"k": a["Fk"].float(), "v": a["Fv"].float()}            # [36, 8, 128, 128]: y = F (x - mu)
        self.F = {t: f.detach() for t, f in self.F.items()}               # assets may carry requires_grad
        self.G = {t: torch.linalg.inv(self.F[t].double()).float().detach() for t in "kv"}
        self.mu = {"k": a["mk"].float().detach(), "v": a["mv"].float().detach()}           # [36, 8, 128]
        theta = float(getattr(getattr(model, "config", None), "rope_theta", 1000000.0))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD))
        self.lv, self.mid, self.D = _lloyd_tables(MAXB, dev)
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
    def _score_chunks(self, kv, ids, start, S, nq):
        """Official-KVzip-style chunked reconstruction (methods/sel). Each chunk of CHUNK_SZ context tokens is
        teacher-forced as [repeat prompt (+ last CHUNK_PREV tokens of the previous chunk) + SUFFIX + chunk] at
        positions S.. on top of the full cache; a cached token of the chunk is scored by the attention it gets
        under a softmax restricted to sink (< start) + own chunk + feed, aggregated over the group's queries by
        max (AGG "max") or sum (AGG "mean").
        Returns (score [36, 8, S], Qc[li] [nq, 32, 128] probe queries sampled across the chunk passes (post-RoPE),
        qpos [nq] their true positions)."""
        dev = kv[0][0].device
        smax = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        ssum = torch.zeros(N_LAYERS, N_KV, S, device=dev) if AGG == "mean" else None
        suf = self.tok(SUFFIX, add_special_tokens=False)["input_ids"]
        p1 = self.tok(REPEAT_TEXT, add_special_tokens=False)["input_ids"]
        p2 = self.tok(REPEAT_TEXT2, add_special_tokens=False)["input_ids"]
        ns = start
        bounds = list(range(start, S, CHUNK_SZ)) + [S]
        feeds = []
        for i in range(len(bounds) - 1):
            c0, c1 = bounds[i], bounds[i + 1]
            pre = p1 if i == 0 else p2 + ids[max(start, c0 - CHUNK_PREV):c0]
            feeds.append(pre + suf + ids[c0:c1])
        Ts = [len(f) for f in feeds]
        cum = [0]
        for t in Ts:
            cum.append(cum[-1] + t)
        qb = [int(round(nq * c / cum[-1])) for c in cum]                     # probe queries per chunk (sum = nq)
        Qp = [[] for _ in range(N_LAYERS)]
        qpos = []
        for i in range(len(feeds)):
            c0, c1 = bounds[i], bounds[i + 1]
            feed, T, nc = feeds[i], Ts[i], c1 - c0
            npk = qb[i + 1] - qb[i]
            pick = torch.linspace(0, T - 1, npk, device=dev).long() if npk > 0 else None
            if pick is not None:
                qpos.append(S + pick)

            def scorer(li, q, Ka, scaling, c0=c0, c1=c1, nc=nc, T=T, pick=pick):
                if pick is not None:
                    Qp[li].append(q[:, pick].transpose(0, 1).float())
                Kl = torch.cat([Ka[:, :ns], Ka[:, c0:c1], Ka[:, S:]], 1)
                for s0 in range(0, T, SCORE_SUB):
                    s1 = min(T, s0 + SCORE_SUB)
                    m = s1 - s0
                    qs = q[:, s0:s1].reshape(N_KV, GRP * m, HD)
                    causal = (torch.arange(T, device=dev)[None, :] >
                              (s0 + torch.arange(m, device=dev)).repeat(GRP)[:, None])[None]
                    lg = torch.matmul(qs, Kl.transpose(1, 2)).float().mul_(scaling)
                    lg[:, :, ns + nc:].masked_fill_(causal, float("-inf"))
                    pr = torch.softmax(lg, -1)[:, :, ns:ns + nc]
                    del lg
                    torch.maximum(smax[li, :, c0:c1], pr.amax(1), out=smax[li, :, c0:c1])
                    if ssum is not None:
                        ssum[li, :, c0:c1] += pr.sum(1)
                    del pr

            self._tf(kv, feed, S, scorer)
        Qc = [torch.cat(Qp[li], 0) for li in range(N_LAYERS)]
        return (ssum if ssum is not None else smax), Qc, torch.cat(qpos)

    @torch.no_grad()
    def _selfstudy(self, kv, S):
        """greedy-generate SELFQ_GEN tokens after SELFQ_TEXT on top of the full cache (cache untouched) -> feed ids"""
        dev = kv[0][0].device
        prompt = self.tok(SELFQ_TEXT + SUFFIX, add_special_tokens=False)["input_ids"]
        cache = DynamicCache()
        for li in range(N_LAYERS):
            cache.update(kv[li][0], kv[li][1], li)
        x = torch.tensor([prompt], device=dev)
        out = list(prompt)
        eos = {151645, 151643}
        for _ in range(SELFQ_GEN):
            lg = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            t = int(lg[0, -1].argmax())
            if t in eos:
                break
            out.append(t)
            x = torch.tensor([[t]], device=dev)
        del cache
        self._sq_text = self.tok.decode(out[len(prompt):])[:400]
        return out

    def _qstats(self, which, li, X, m, budget):
        """exactly _encode's per-layer stats + _alloc bits for X [8, S, 128] (pre-RoPE), mask m [8, S]"""
        Y = torch.matmul(X - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
        mf = m[..., None].float()
        n = mf.sum(1).clamp_min(1)
        mu = (Y * mf).sum(1) / n if STORE_MEAN else torch.zeros(N_KV, HD, device=X.device)
        var = (((Y - mu[:, None]) ** 2) * mf).sum(1) / n
        mean16 = mu.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        g = ((sd16.float() ** 2)[..., None] * self.gain).flatten(1)           # [8, 128*MAXB]
        idx = g.topk(min(int(budget), g.shape[-1]), dim=-1).indices
        sel = torch.zeros_like(g, dtype=torch.bool)
        sel.scatter_(-1, idx, True)
        bits = sel.view(N_KV, HD, MAXB).sum(-1).to(torch.uint8)
        return mean16, sd16, bits

    def _fq(self, X, which, li, st):
        """fake-quantize X [8, T, 128] (pre-RoPE) with frozen stats; straight-through gradient"""
        mean16, sd16, bits = st
        mean, sd = mean16.float()[:, None], sd16.float()[:, None]
        Y = torch.matmul(X - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
        Z = (Y - mean) / sd
        Zq = torch.zeros_like(Z)
        bl = bits.long()[:, None, :].expand_as(Z)
        with torch.no_grad():
            for b in range(1, MAXB + 1):
                if not bool((bits == b).any()):
                    continue
                Zq = torch.where(bl == b, self.lv[b][torch.bucketize(Z, self.mid[b])], Zq)
        Zs = torch.where(bl > 0, Z + (Zq - Z).detach(), Zq)
        return torch.matmul(Zs * sd + mean, self.G[which][li].transpose(1, 2)) + self.mu[which][li][:, None]

    def _am(self, kv, Qc, keep, S, T, nraw, extra=None, qpos=None, qb=None):
        """In place: per (layer, kv-head), optimize the kept entries' K (RoPE'd) and V with Adam so that, for probe
        queries q, softmax(q C_k^T) C_v ~ softmax(q K^T) V and logsumexp(q C_k^T) ~ logsumexp(q K^T).
        qpos: positions the probe queries were RoPE'd at (default: linspace over the single repeat feed S..S+T-1)."""
        dev = keep.device
        if qpos is None:
            qpos = S + torch.linspace(0, T - 1, Qc[0].shape[0], device=dev).long()
        if extra is not None:                                                 # natural-reading prefill queries
            Qc = [torch.cat([Qc[li], extra[0][li]], 0) for li in range(N_LAYERS)]
            qpos = torch.cat([qpos, extra[1]])
        nq = Qc[0].shape[0]
        cos0, sin0 = _rope_cs(qpos, self.inv_freq)
        g = torch.Generator(device=dev)
        g.manual_seed(0)
        cos1, sin1 = _rope_cs(S + torch.randint(0, AM_POSJIT, (nq,), device=dev, generator=g), self.inv_freq)
        perm = torch.randperm(nq * GRP, device=dev, generator=g)
        nval = max(1, (nq * GRP) // 10)
        vi, ti = perm[:nval], perm[nval:]
        scale = HD ** -0.5
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        l0s, l1s, v0s, v1s = [], [], [], []
        if AM_QAT:
            self._qst = {"k": {}, "v": {}}
            cosS, sinS = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        try:
            for li in range(N_LAYERS):
                Q = Qc[li]                                                    # [nq, 32, 128] RoPE'd at qpos
                Qp = Q * cos0[:, None] - _rot_half(Q) * sin0[:, None]
                Q = (Qp * cos1[:, None] + _rot_half(Qp) * sin1[:, None]).view(nq, N_KV, GRP, HD)
                q = Q.permute(1, 0, 2, 3).reshape(N_KV, nq * GRP, HD).contiguous()   # [8, n, 128]
                K = kv[li][0][0].float()                                      # [8, S, 128]
                V = kv[li][1][0].float()
                if AM_QAT:                                                    # freeze quantizer stats (pre-AM)
                    with torch.no_grad():
                        mq = keep[li].clone()
                        mq[:, :nraw] = False
                        stk = self._qstats("k", li, K * cosS - _rot_half(K) * sinS, mq, qb[0])
                        stv = self._qstats("v", li, V, mq, qb[1])
                        self._qst["k"][li], self._qst["v"][li] = stk, stv
                cnt = keep[li].sum(-1) * (keep[li].sum(-1) <= AM_MAXT)        # [8]; dense heads skipped (cnt 0)
                Tm = int(cnt.max())
                if Tm == 0:
                    continue
                kl = keep[li] & (cnt > 0)[:, None]
                order = torch.argsort((~kl).to(torch.int8), dim=-1, stable=True)[:, :Tm]   # kept first
                valid = torch.arange(Tm, device=dev)[None, :] < cnt[:, None]  # [8, Tm]
                n = q.shape[1]
                lse = torch.empty(N_KV, n, device=dev)
                O = torch.empty(N_KV, n, HD, device=dev)
                with torch.no_grad():
                    for h in range(N_KV):
                        lg = (q[h] @ K[h].T) * scale
                        lse[h] = torch.logsumexp(lg, -1)
                        O[h] = torch.softmax(lg, -1) @ V[h]
                        del lg
                    on = (O[:, ti] ** 2).sum(-1).mean(-1).clamp_min(1e-12)    # [8]
                    onv = (O[:, vi] ** 2).sum(-1).mean(-1).clamp_min(1e-12)
                    sk = K.std(dim=(1, 2))[:, None, None]
                    sv = V.std(dim=(1, 2))[:, None, None]
                    Ck0 = torch.gather(K, 1, order[..., None].expand(-1, -1, HD))
                    Cv0 = torch.gather(V, 1, order[..., None].expand(-1, -1, HD))
                    free = (valid & (order >= nraw)).float()[..., None]       # raw sink entries stay exact
                    act = (cnt > 0).float()                                   # heads being optimized
                    if AM_QAT:
                        cP, sP = cosS[order], sinS[order]                         # [8, Tm, 128]
                        fb = free.bool()
                    negm = torch.zeros(N_KV, 1, Tm, device=dev).masked_fill(~valid[:, None, :] & (cnt > 0)[:, None, None],
                                                                            float("-inf"))
                dk = torch.zeros_like(Ck0, requires_grad=True)
                dv = torch.zeros_like(Cv0, requires_grad=True)
                opt = torch.optim.Adam([dk, dv] if AM_KEYS else [dv], lr=AM_LR)

                def loss_on(sel, norm):
                    Ck = Ck0 + sk * dk * free
                    Cv = Cv0 + sv * dv * free
                    if AM_QAT:
                        Kq = self._fq(Ck * cP - _rot_half(Ck) * sP, "k", li, stk)
                        Ck = torch.where(fb, Kq * cP + _rot_half(Kq) * sP, Ck)
                        Cv = torch.where(fb, self._fq(Cv, "v", li, stv), Cv)
                    lgc = torch.matmul(q[:, sel], Ck.transpose(1, 2)) * scale + negm
                    o = torch.matmul(torch.softmax(lgc, -1), Cv)
                    e = ((o - O[:, sel]) ** 2).sum(-1).mean(-1) / norm
                    m = ((torch.logsumexp(lgc, -1) - lse[:, sel]) ** 2).mean(-1)
                    per = (e + AM_LAM * m) * act
                    return per.sum(), per[act > 0]

                with torch.enable_grad():
                    for it in range(AM_IT):
                        opt.zero_grad(set_to_none=True)
                        L, per = loss_on(ti, on)
                        if it == 0:
                            l0s += per.tolist()
                            with torch.no_grad():
                                v0s += loss_on(vi, onv)[1].tolist()
                        L.backward()
                        opt.step()
                with torch.no_grad():
                    l1s += loss_on(ti, on)[1].tolist()
                    v1s += loss_on(vi, onv)[1].tolist()
                    Ck = (Ck0 + sk * dk * free).to(kv[li][0].dtype)
                    Cv = (Cv0 + sv * dv * free).to(kv[li][1].dtype)
                    for h in range(N_KV):
                        c = int(cnt[h])
                        if c:
                            kv[li][0][0, h, order[h, :c]] = Ck[h, :c]
                            kv[li][1][0, h, order[h, :c]] = Cv[h, :c]
                del dk, dv, opt, O, lse, q, K, V
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        mean = lambda x: round(sum(x) / max(len(x), 1), 4)
        return dict(am_train0=mean(l0s), am_train1=mean(l1s), am_val0=mean(v0s), am_val1=mean(v1s))

    @torch.no_grad()
    def _mass_dup(self, kv, Qc, keep):
        """kept attention mass per (layer, kv-head) under sampled reconstruction queries -> repeat counts uint8 [36, 8]"""
        S = keep.shape[-1]
        scale = HD ** -0.5
        mass = torch.ones(N_LAYERS, N_KV, device=keep.device)
        for li in range(N_LAYERS):
            for h in range(N_KV):
                Q = Qc[li][:, h * GRP:(h + 1) * GRP].reshape(-1, HD)
                p = torch.softmax((Q @ kv[li][0][0, h].float().T) * scale, -1)    # [nq, S]
                mass[li, h] = (p * keep[li, h].float()).sum(-1).mean()
                del p
        cnt = keep.sum(-1).clamp_min(1)
        m = (1.0 / mass.clamp_min(1e-3)).pow(MASS_POW).round().clamp(1, MASS_MAX)
        m = torch.minimum(m, (S // cnt).float().clamp_min(1))
        st = dict(mass_mean=round(float(mass.mean()), 3), mass_min=round(float(mass.min()), 3),
                  dup_mean=round(float(m.mean()), 2))
        return m.to(torch.uint8), st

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
        qst = getattr(self, "_qst", None)
        if qst:                                                           # AM_QAT: frozen stats seen by the optimizer
            for li, (m16, s16, b8) in qst[which].items():
                mean16[li], sd16[li], bits[li] = m16, s16, b8
        if which == "k":                                                  # expected logit-noise variance per head
            self._lnv = (self.D[bits.long()] * sd16.float() ** 2).sum(-1) / HD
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
        global N_QCOMP
        nq0 = N_QCOMP
        if REFIT_V or MASS_DUP:
            N_QCOMP = REFIT_NQ
        if AM:
            N_QCOMP = AM_NQ
        qpos = None
        try:
            feed = rep + ids[start:]
            if SCORER == "chunk":
                smax, Qc, qpos = self._score_chunks(kv, ids, start, S, N_QCOMP)
            else:
                smax, Qc = self._score(kv, feed, S)
        finally:
            N_QCOMP = nq0
        sq_q = None
        if SELFQ_GEN:
            sfeed = self._selfstudy(kv, S)
            nq0 = N_QCOMP
            N_QCOMP = len(sfeed)
            try:
                ssm, sq_q = self._score(kv, sfeed, S)
            finally:
                N_QCOMP = nq0
            if SELFQ_W:
                smax = torch.maximum(smax, SELFQ_W * ssm)
            del ssm
        torch.cuda.synchronize()
        t1 = time.time()
        if VNORM:
            vn = torch.stack([kv[li][1][0].float().norm(dim=-1) for li in range(N_LAYERS)])   # [36, 8, S]
            smax = smax * vn.pow(VNORM)
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:N_SINK] = True
        forced[max(0, S - KEEP_LAST):] = True
        s = smax.masked_fill(forced, float("inf"))
        if LAYER_SHARED:                                                     # all heads of a layer keep the same tokens
            s = s.amax(1, keepdim=True).expand_as(s).contiguous()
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
        amst = {}
        if AM:
            extra = None
            if AM_SELFQ and queries is not None and queries[0] is not None:
                W = queries[0].shape[2]
                extra = ([queries[li][0].transpose(0, 1).float() for li in range(N_LAYERS)],   # [W, 32, 128]
                         torch.arange(S - W, S, device=dev))
            if sq_q is not None:                                              # self-study queries at S..S+len
                W2 = sq_q[0].shape[0]
                sq = ([sq_q[li] for li in range(N_LAYERS)], torch.arange(S, S + W2, device=dev))
                extra = sq if extra is None else ([torch.cat([extra[0][li], sq[0][li]], 0) for li in range(N_LAYERS)],
                                                  torch.cat([extra[1], sq[1]]))
            if AM_QAT:
                assert len(tiers) == 1 and not ALLOC_GLOBAL and EMP_LB > MAXB and not VM_K and not VM_V
                assert DENSE_THR > 1.0 and LAYER_CAP >= 1.0
            amst = self._am(kv, Qc, s >= top[ktot - 1], S, len(feed), nraw, extra, qpos, qb=(tiers[0][1], tiers[0][2]))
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
        self._qst = None
        dup, mstat = None, {}
        if MASS_DUP:
            dup, mstat = self._mass_dup(kv, Qc, keep)
        del Qc
        out = {"S": S, "nraw": nraw, "masks": masks,
               "kr": torch.stack([kv[li][0][0, :, :nraw] for li in range(N_LAYERS)]),
               "vr": torch.stack([kv[li][1][0, :, :nraw] for li in range(N_LAYERS)]),
               "k": ek, "v": ev}
        if dup is not None:
            out["dup"] = dup
        torch.cuda.synchronize()
        self.last_stats = dict(kept_frac=round(float(keep.float().mean()), 4), nfit=nfit, **mstat, **amst, sq_text=getattr(self, "_sq_text", ""), lnv_mean=round(float(self._lnv.mean()), 3),
                               lnv_med=round(float(self._lnv.median()), 3), lnv_max=round(float(self._lnv.max()), 3), t_score=round(t1 - t0, 2),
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
            if "dup" in c:                                                    # repeat kept entries m_h times
                m = c["dup"][li].long()
                cl = (cnt[li] * m).tolist()
                L = max(max(cl), 1)
                od = torch.zeros(N_KV, L, dtype=torch.long, device=dev)
                for h in range(N_KV):
                    n_h = int(cnt[li][h])
                    if n_h:
                        od[h, :cl[h]] = order[h, :n_h].repeat(int(m[h]))
                order = od
                cntl = torch.tensor(cl, device=dev)
            else:
                cntl = cnt[li]
            Kc = torch.gather(K, 1, order[..., None].expand(-1, -1, HD))
            Vc = torch.gather(V, 1, order[..., None].expand(-1, -1, HD))
            del K, V
            M = torch.arange(L, device=dev)[None, :] < cntl[:, None]
            Kc[~M] = 0
            Vc[~M] = 0
            if bool(M.all()):
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16)))
            else:
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16), M[None]))
        return out

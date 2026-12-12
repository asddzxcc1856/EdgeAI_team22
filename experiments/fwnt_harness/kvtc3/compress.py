"""KVTC2: the v2 KVTC pipeline (no token eviction) with a better quantizer.

Same transform as the team's v2 submission (official 12.41x / 99.91): keys are de-RoPE'd, the 8 KV heads of a
layer are concatenated (1024 dims) and projected on a fixed per-(layer, K|V) PCA basis of rank 512 from assets.pt
(the v2 bases). Changes, all in the quantizer:
  * per-sample, per-component mean and std (bf16) instead of per-group min/max shared by 16 components;
  * per-sample greedy (reverse water-filling) integer bit allocation over the 512 components, from the actual
    variances, instead of a fixed calibration allocation that only truncates the rank;
  * Gaussian Lloyd-Max levels for 1..8 bits instead of uniform min/max levels;
  * optional key weighting: a component's distortion is weighted by the query energy it meets (from the
    post-RoPE queries handed to compress(), averaged over RoPE pairs; no model use in decompress);
  * every code goes into one uint8 buffer (few tensors -> little torch.save overhead); no bf16 recent window by
    default (the question is fed after decompress(), so the end of the context is not special).
First SINK tokens are stored in bf16.

KVTC3 (ec = 1, default): same transform, tiers and eviction, but each (layer, K|V, tier) group is coded with
entropy-coded scalar quantization (ECSQ) instead of integer-bit Lloyd-Max: one uniform step per group chosen so the
model rate fits the budget (continuous reverse water-filling), static quantized-Gaussian tables on a 1/16-octave
grid and an exact rANS coder on the GPU. The ECSQ / rANS class is ported from Jerry's methods/tce (team branch
Jerry, docs/ecsq.md). K components keep the query-energy weighting through a per-component int8 scale code.
"""
import math
import os

import torch
import triton
import triton.language as tl

THETA, HD, NH = 1_000_000.0, 128, 8
LOG2E = 1.4426950408889634


# ---------------------------------------------------------------------- Triton kernels for the scoring pass
@triton.jit
def _attn_fwd(Q, K, V, O, LSE, T, L, q_off, scale2,
              GRPc: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    """Flash forward, GQA, bottom-right causal: query i (abs. key index q_off + i) sees keys j <= q_off + i.
    Q [NQ, T, D], K/V [NH, L, D], O [NQ, T, D]; LSE [NQ, T] in log2 units of (q.k * scale)."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kh = h // GRPc
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    rmask = offs_m < T
    q = tl.load(Q + h * T * D + offs_m[:, None] * D + offs_d[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum(L, q_off + (pid_m + 1) * BM)
    kb = K + kh * L * D
    vb = V + kh * L * D
    for n0 in range(0, hi, BN):
        cols = n0 + offs_n
        cm = cols < L
        k = tl.load(kb + cols[:, None] * D + offs_d[None, :], mask=cm[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale2
        ok = (cols[None, :] <= (q_off + offs_m[:, None])) & cm[None, :]
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vb + cols[:, None] * D + offs_d[None, :], mask=cm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + h * T * D + offs_m[:, None] * D + offs_d[None, :], acc.to(O.dtype.element_ty), mask=rmask[:, None])
    tl.store(LSE + h * T + offs_m, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _maxp(Q, K, LSE, OUT, T, L, S, scale2,
          GRPc: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    """OUT[kh, j] = max over the group's query heads and all T queries of the attention probability on cached
    key j < S (every cached key is visible to every query)."""
    pid_n = tl.program_id(0)
    kh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BM)
    cm = offs_n < S
    k = tl.load(K + kh * L * D + offs_n[:, None] * D + offs_d[None, :], mask=cm[:, None], other=0.0)
    best = tl.zeros([BN], tl.float32)
    for g in range(GRPc):
        h = kh * GRPc + g
        for m0 in range(0, T, BM):
            rows = m0 + offs_m
            rm = rows < T
            q = tl.load(Q + h * T * D + rows[:, None] * D + offs_d[None, :], mask=rm[:, None], other=0.0)
            lse = tl.load(LSE + h * T + rows, mask=rm, other=float("inf"))
            s = tl.dot(q, tl.trans(k)) * scale2
            p = tl.exp2(s - lse[:, None])
            best = tl.maximum(best, tl.max(p, 0))
    tl.store(OUT + kh * S + offs_n, best, mask=cm)


def _tri_attn(Q, Ka, Va, q_off, scale):
    """Q [NQ, T, D] bf16 contiguous; Ka/Va [NH, L, D] bf16 contiguous -> O [NQ, T, D] bf16, LSE [NQ, T] fp32."""
    nq, T, D = Q.shape
    L = Ka.shape[1]
    O = torch.empty_like(Q)
    lse = torch.empty(nq, T, device=Q.device, dtype=torch.float32)
    BM, BN = 64, 64
    _attn_fwd[(triton.cdiv(T, BM), nq)](Q, Ka, Va, O, lse, T, L, q_off, scale * LOG2E,
                                         GRPc=nq // Ka.shape[0], BM=BM, BN=BN, D=D, num_warps=4, num_stages=2)
    return O, lse


def _tri_maxp(Q, Ka, lse, S, scale):
    nq, T, D = Q.shape
    nh, L = Ka.shape[0], Ka.shape[1]
    out = torch.empty(nh, S, device=Q.device, dtype=torch.float32)
    BM, BN = 64, 128
    _maxp[(triton.cdiv(S, BN), nh)](Q, Ka, lse, out, T, L, S, scale * LOG2E,
                                    GRPc=nq // nh, BM=BM, BN=BN, D=D, num_warps=4, num_stages=2)
    return out
D_IN = NH * HD
NQ = 32
GRP = NQ // NH
REPEAT_TEXT = "\n\nRepeat the previous context exactly."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CHUNK, SUB = int(os.environ.get("KVT2_CHUNK", "2048")), 256


def _rope(x, sign, pos):  # x [H, T, HD]; rotate by sign * theta(pos)
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=x.device, dtype=torch.float32) / HD))
    ang = pos.float()[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    h = HD // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + sign * rot * sin


def _lloyd(maxb):
    """Gaussian Lloyd-Max levels and thresholds (float64, CPU, deterministic) and distortions D[0..maxb]."""
    x = torch.linspace(-8, 8, 160001, dtype=torch.float64)
    p = torch.exp(-x * x / 2)
    p /= p.sum()
    levels, thr, D = {}, {}, [1.0]
    for b in range(1, maxb + 1):
        n = 1 << b
        lv = torch.linspace(-1, 1, n, dtype=torch.float64) * (0.8 + 0.45 * b)
        for _ in range(200):
            th = (lv[1:] + lv[:-1]) / 2
            idx = torch.bucketize(x, th)
            num = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, p * x)
            den = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, p)
            lv = torch.where(den > 0, num / den.clamp_min(1e-300), lv)
        th = (lv[1:] + lv[:-1]) / 2
        idx = torch.bucketize(x, th)
        D.append(float((p * (x - lv[idx]) ** 2).sum()))
        levels[b], thr[b] = lv.float(), th.float()
    return levels, thr, D


def _planes(b):
    out, left = [], b
    for w in (8, 4, 2, 1):
        while left >= w:
            out.append(w)
            left -= w
    return out


def _pack(codes, w):  # codes uint8 [M] < 2**w -> uint8 [ceil(M*w/8)]
    if w == 8:
        return codes
    per = 8 // w
    pad = (-codes.numel()) % per
    if pad:
        codes = torch.cat([codes, codes.new_zeros(pad)])
    sh = torch.arange(per, device=codes.device, dtype=torch.uint8) * w
    return (codes.view(-1, per) << sh).sum(1, dtype=torch.int32).to(torch.uint8)


def _unpack(by, w, M):
    if w == 8:
        return by[:M]
    per = 8 // w
    sh = torch.arange(per, device=by.device, dtype=torch.uint8) * w
    return ((by.unsqueeze(1) >> sh) & ((1 << w) - 1)).reshape(-1)[:M]


def _nbytes(M, w):
    return M if w == 8 else (M * w + 7) // 8


# ---------------------------------------------------------------------- ECSQ + rANS (ported from methods/tce)
NSUB = 16             # log2 grid for scales / steps: 1/NSUB octave
K_LO = -48            # components with sigma/step < 2^(K_LO/NSUB) are not coded (reconstructed at the mean)
K_HI = 104            # finest step: sigma / step <= 2^(K_HI / NSUB)
TAIL = 16.0           # model support: |q| <= TAIL * sigma / step
LANE_T = 4096         # rANS symbols per lane (= parallel steps)
RANS_PB = 16
RANS_M = 1 << RANS_PB


class _ECSQ:
    def __init__(self, dev, nsub=NSUB, k_lo=K_LO, k_hi=K_HI, tail=TAIL, lane_t=LANE_T):
        self.dev, self.nsub, self.k_lo, self.k_hi, self.T = dev, nsub, k_lo, k_hi, lane_t
        ks = torch.arange(k_lo, k_hi + 1, dtype=torch.float64)
        r = 2.0 ** (ks / nsub)                                               # [NK] sigma / step
        Q = torch.ceil(tail * r + 0.5).long()
        Qm = int(Q.max())
        A = 2 * Qm + 1
        q = torch.arange(-Qm, Qm + 1, dtype=torch.float64)                   # [A]
        aq = q.abs()
        lo = torch.where(aq == 0, torch.zeros_like(aq), aq - 0.5)            # |v| interval of each |q|
        hi = aq + 0.5
        sup = aq[None] <= Q[:, None].double()                                # [NK, A]
        last = aq[None] == Q[:, None].double()
        hi = torch.where(last, torch.full_like(hi[None].expand_as(sup), float("inf")), hi[None].expand_as(sup).clone())
        lo = lo[None].expand_as(sup)
        a, b = lo / r[:, None], hi / r[:, None]                              # in sigma units
        tail_ = lambda x: 0.5 * torch.erfc(x / math.sqrt(2))                 # P(Z > x)
        p = tail_(a) - tail_(b)
        p = torch.where(aq[None] == 0, 1 - 2 * tail_(b), p)                  # q = 0 bin is two-sided
        p = torch.where(sup, p.clamp_min(0), torch.zeros_like(p))
        p = p / p.sum(1, keepdim=True)
        phi = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
        pm = torch.where(aq[None] == 0, torch.ones_like(p), p)
        cen = r[:, None] * (phi(a) - phi(b)) / pm.clamp_min(1e-300)          # E[v | bin] in step units
        mid = torch.where(torch.isinf(hi), lo + 0.5, (lo + hi) / 2)
        cen = torch.where((p > 1e-12) & (aq[None] > 0), cen, mid)
        cen = torch.where(aq[None] == 0, torch.zeros_like(cen), cen) * torch.sign(q)[None]
        nsup = sup.sum(1, keepdim=True)
        f = torch.where(sup, torch.floor(p * (RANS_M - nsup).double()) + 1, torch.zeros_like(p)).long()
        f[torch.arange(len(ks)), p.argmax(1)] += RANS_M - f.sum(1)          # exact total M
        cum = torch.cumsum(f, 1) - f
        self.H = (-(p * torch.log2(f.clamp_min(1).double() / RANS_M)) * sup).sum(1).float()   # bits / symbol
        self.NK, self.A, self.Qm = len(ks), A, Qm
        lut = torch.repeat_interleave(torch.arange(A).repeat(len(ks)), f.flatten())      # [NK * M]
        self.freq = f.flatten().to(dev)
        self.cum = cum.flatten().to(dev)
        self.lut = lut.to(torch.int16).to(dev)
        self.rec = cen.float().flatten().to(dev)
        self.Q = Q.to(dev)
        self.Hd = self.H.to(dev)

    def scale_code(self, s):
        return torch.round(torch.log2(s.clamp_min(2.0 ** -20)) * self.nsub).long()

    def alloc(self, cs, budget):
        """cs [G, C] scale codes, budget bits per vector -> cd [G]: the finest step whose model rate fits."""
        G = cs.shape[0]
        bud = torch.as_tensor(budget, dtype=torch.float32, device=cs.device).expand(G)
        cmin = cs.max(1).values - self.k_hi
        cmax = cs.max(1).values - self.k_lo + 1
        nc = int((cmax - cmin).max()) + 1
        cand = cmin[:, None] + torch.arange(nc, device=cs.device)[None]      # [G, nc]
        out = torch.empty(G, dtype=torch.long, device=cs.device)
        for g0 in range(0, G, 64):
            kk = cs[g0:g0 + 64, :, None] - cand[g0:g0 + 64, None, :] - self.k_lo
            h = torch.where(kk >= 0, self.Hd[kk.clamp(0, self.NK - 1)], torch.zeros((), device=cs.device))
            R = h.sum(1)
            ok = R <= bud[g0:g0 + 64, None]
            first = torch.where(ok.any(1), ok.float().argmax(1), torch.full_like(ok[:, 0], nc - 1, dtype=torch.long))
            out[g0:g0 + 64] = cand[g0:g0 + 64].gather(1, first[:, None])[:, 0]
        return out

    def quantize(self, v, k):
        q = torch.floor(v.abs() + 0.5).clamp_min(0)
        q = torch.minimum(q, self.Q[k].to(q.dtype)) * torch.sign(v)
        return q.long() + self.Qm

    def dequant(self, sym, k):
        return self.rec[k * self.A + sym]

    def encode(self, syms, ks):
        """syms, ks: lists of int16 chunks (consumed: the lists are emptied to free memory early); the symbols in
        order form a sequence of N -> (words int16, counts int16 [L]). Symbol i goes to lane i % L at step i // L."""
        dev = syms[0].device
        N = sum(s.numel() for s in syms)
        T = self.T
        Ln = max(1, -(-N // T))
        flat = torch.full((T * Ln,), self.Qm, dtype=torch.int32, device=dev)  # pad: symbol 0 of table 0
        o = 0
        while syms:
            s, k = syms.pop(0), ks.pop(0)
            flat[o:o + s.numel()] = k.to(torch.int32) * self.A + s.to(torch.int32)
            o += s.numel()
            del s, k
        flat = flat.view(T, Ln)
        x = torch.full((Ln,), 1 << 16, dtype=torch.long, device=dev)
        out = torch.zeros(Ln * (T + 1), dtype=torch.int32, device=dev)
        base = torch.arange(Ln, device=dev) * (T + 1)
        cnt = torch.zeros(Ln, dtype=torch.long, device=dev)
        for t in range(T - 1, -1, -1):
            fi = flat[t]
            f = self.freq[fi]
            emit = x >= (f << 16)
            out[base + cnt] = (x & 0xFFFF).to(torch.int32)
            cnt += emit
            x = torch.where(emit, x >> 16, x)
            x = (x // f) * RANS_M + x % f + self.cum[fi]
        del flat
        out = out.view(Ln, T + 1)
        pieces = []
        j = torch.arange(T + 1, device=dev)[None]
        j3 = torch.arange(T + 3, device=dev)[None]
        for a in range(0, Ln, 2048):
            c = cnt[a:a + 2048]
            xx = x[a:a + 2048]
            w = out[a:a + 2048].gather(1, (c[:, None] - 1 - j).clamp_min(0)).long()
            w = torch.cat([(xx >> 16)[:, None], (xx & 0xFFFF)[:, None], w], 1)
            pieces.append((w[j3 < (c + 2)[:, None]] - 32768).to(torch.int16))
        return torch.cat(pieces), (cnt + 2 - 32768).to(torch.int16)

    def decode(self, stream, counts, k, N):
        dev = k.device
        T = self.T
        Ln = counts.numel()
        tot = counts.long() + 32768
        words = stream.long() + 32768
        off = torch.cumsum(tot, 0) - tot
        kp = torch.zeros(T * Ln, dtype=torch.int16, device=dev)
        kp[:N] = k.to(torch.int16)
        kp = kp.view(T, Ln)
        x = (words[off] << 16) | words[off + 1]
        ptr = off + 2
        last = words.numel() - 1
        out = torch.empty(T, Ln, dtype=torch.int16, device=dev)
        for t in range(T):
            kt = kp[t].long()
            slot = x & (RANS_M - 1)
            s = self.lut[kt * RANS_M + slot].long()
            fi = kt * self.A + s
            x = self.freq[fi] * (x >> 16) + slot - self.cum[fi]
            need = x < (1 << 16)
            w = words[ptr.clamp(max=last)]
            x = torch.where(need, (x << 16) | w, x)
            ptr += need
            out[t] = s.to(torch.int16)
        self.last_state_ok = bool((x == (1 << 16)).all())
        return out.flatten()[:N]


class KVCompressor:
    query_window = 64
    _score_cache = {}

    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tok = tokenizer
        path = os.environ.get("KVT2_ASSETS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
        A = torch.load(path, map_location="cpu")
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Vb = {w: [t.to(self.dev) for t in A["V_" + w]] for w in ("k", "v")}   # [1024, r] fp16
        self.mu = {w: [t.to(self.dev).float() for t in A["mu_" + w]] for w in ("k", "v")}
        self.wv = [t.to(self.dev).float() for t in A["wv"]] if "wv" in A else None  # optional V weights [r]
        self.maxb = 8
        lv, th, D = _lloyd(self.maxb)
        self.lv = {b: t.to(self.dev) for b, t in lv.items()}
        self.th = {b: t.to(self.dev) for b, t in th.items()}
        self.gain = torch.tensor([D[b] - D[b + 1] for b in range(self.maxb)], device=self.dev)  # [maxb]
        e = os.environ.get
        self.bk = float(e("KVT2_BK", "1.0"))      # bits per original K coordinate (1024 per token per layer)
        self.bv = float(e("KVT2_BV", "1.0"))
        self.sink = int(e("KVT2_SINK", "4"))
        self.recent = int(e("KVT2_RECENT", "0"))
        self.kw = int(e("KVT2_KW", "1"))          # weight K components by query energy
        self.vwt = int(e("KVT2_VW", "1"))         # weight V components by assets["wv"] (if present)
        self.lay_bk = None                          # optional per-layer budget multipliers (list of 36)
        # token tiers (no eviction): the top `tier` fraction of context tokens by KVzip-style importance get
        # (bk_hi, bv_hi) bits per coordinate, the others (bk, bv). tier = 0 disables the scoring pass.
        self.tier = float(e("KVT2_TIER", "0"))
        self.bk_hi = float(e("KVT2_BKHI", "1.5"))
        self.bv_hi = float(e("KVT2_BVHI", "1.5"))
        self.evict = float(e("KVT2_EVICT", "0"))    # bottom fraction of context tokens dropped (query-agnostic)
        self.tier_global = int(e("KVT2_TGLOBAL", "1"))  # threshold over all layers (else per layer)
        self.ec = int(e("KVT2_EC", "1"))              # 1: ECSQ + rANS coder, 0: Lloyd-Max bit planes (kvtc2)
        self.ecsq = _ECSQ(self.dev)
        if self.dev.type == "cuda":  # JIT-compile the Triton kernels now, not inside the first timed sample
            try:
                g = torch.Generator(device="cpu").manual_seed(0)
                q = torch.randn(NQ, 70, HD, generator=g).to(self.dev, torch.bfloat16)
                kk = torch.randn(NH, 150, HD, generator=g).to(self.dev, torch.bfloat16)
                o, ls = _tri_attn(q, kk, kk, 80, HD ** -0.5)
                _tri_maxp(q, kk, ls, 80, HD ** -0.5)
                torch.cuda.synchronize()
            except Exception:
                pass

    # ------------------------------------------------------------------ importance (query-agnostic)
    @torch.no_grad()
    def _score(self, kv, feed, S):
        """KVzip-style: teacher-force `feed` ("repeat the previous context" + the context) at positions S.. on
        top of the full cache; return the max attention probability any feed query puts on each cached token,
        max over all heads of a layer: [36, S]. Attention runs in Triton (flash forward + a max-prob pass)."""
        mdl = self.model.model
        dev = kv[0][0].device
        T = len(feed)
        H = mdl.embed_tokens(torch.tensor([feed], device=dev))
        cos, sin = mdl.rotary_emb(H, torch.arange(S, S + T, device=dev)[None])
        cos, sin = cos[:, None], sin[:, None]
        smax = torch.zeros(len(mdl.layers), S, device=dev)
        h2 = HD // 2

        def rope(x, c, s):
            return x * c + torch.cat([-x[..., h2:], x[..., :h2]], -1) * s

        for li, layer in enumerate(mdl.layers):
            att = layer.self_attn
            Kc, Vc = kv[li][0][0], kv[li][1][0]
            Ka = torch.empty(NH, S + T, HD, dtype=Kc.dtype, device=dev)
            Va = torch.empty_like(Ka)
            Ka[:, :S], Va[:, :S] = Kc, Vc
            Q = torch.empty(NQ, T, HD, dtype=Kc.dtype, device=dev)
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                c = c1 - c0
                x = layer.input_layernorm(H[:, c0:c1])
                q = att.q_norm(att.q_proj(x).view(1, c, NQ, HD)).transpose(1, 2)
                k = att.k_norm(att.k_proj(x).view(1, c, NH, HD)).transpose(1, 2)
                v = att.v_proj(x).view(1, c, NH, HD).transpose(1, 2)
                cc, ss = cos[..., c0:c1, :], sin[..., c0:c1, :]
                Q[:, c0:c1] = rope(q, cc, ss)[0]
                Ka[:, S + c0:S + c1] = rope(k, cc, ss)[0]
                Va[:, S + c0:S + c1] = v[0]
            O, lse = _tri_attn(Q, Ka, Va, S, att.scaling)
            smax[li] = _tri_maxp(Q, Ka, lse, S, att.scaling).amax(0)
            del Q, lse, Ka, Va
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                o = O[:, c0:c1].permute(1, 0, 2).reshape(1, c1 - c0, NQ * HD)
                H[:, c0:c1] = H[:, c0:c1] + att.o_proj(o)
            del O
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                H[:, c0:c1] = H[:, c0:c1] + layer.mlp(layer.post_attention_layernorm(H[:, c0:c1]))
        return smax

    @torch.no_grad()
    def _score_torch(self, kv, feed, S):
        """Reference implementation of _score in plain torch (slow: ~50 s at 16k on a 5090). Returns [36, S]."""
        mdl = self.model.model
        dev = kv[0][0].device
        T = len(feed)
        H = mdl.embed_tokens(torch.tensor([feed], device=dev))
        cos, sin = mdl.rotary_emb(H, torch.arange(S, S + T, device=dev)[None])
        cos, sin = cos[:, None], sin[:, None]
        smax = torch.zeros(len(mdl.layers), NH, S, device=dev)
        h2 = HD // 2

        def rope(x, c, s):
            return x * c + torch.cat([-x[..., h2:], x[..., :h2]], -1) * s

        for li, layer in enumerate(mdl.layers):
            att = layer.self_attn
            Kc, Vc = kv[li][0][0], kv[li][1][0]
            Kn = torch.empty(NH, T, HD, dtype=Kc.dtype, device=dev)
            Vn = torch.empty_like(Kn)
            outs = []
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                c = c1 - c0
                x = layer.input_layernorm(H[:, c0:c1])
                q = att.q_norm(att.q_proj(x).view(1, c, NQ, HD)).transpose(1, 2)
                k = att.k_norm(att.k_proj(x).view(1, c, NH, HD)).transpose(1, 2)
                v = att.v_proj(x).view(1, c, NH, HD).transpose(1, 2)
                q, k = rope(q, cos[..., c0:c1, :], sin[..., c0:c1, :]), rope(k, cos[..., c0:c1, :], sin[..., c0:c1, :])
                Kn[:, c0:c1], Vn[:, c0:c1] = k[0], v[0]
                Ka = torch.cat([Kc, Kn[:, :c1]], 1)
                Va = torch.cat([Vc, Vn[:, :c1]], 1)
                for s0 in range(0, c, SUB):
                    s1 = min(c, s0 + SUB)
                    ns = s1 - s0
                    qs = q[0][:, s0:s1].reshape(NH, GRP * ns, HD)
                    hi = c0 + s1
                    lg = torch.matmul(qs, Ka[:, :S + hi].transpose(1, 2)) * att.scaling
                    causal = torch.arange(hi, device=dev)[None, :] > torch.arange(c0 + s0, c0 + s1, device=dev)[:, None]
                    lg[:, :, S:].masked_fill_(causal.repeat(GRP, 1)[None], float("-inf"))
                    pr = torch.softmax(lg.float(), -1)
                    del lg
                    torch.maximum(smax[li], pr[:, :, :S].amax(1), out=smax[li])
                    o = torch.matmul(pr.to(Va.dtype), Va[:, :S + hi])
                    del pr
                    outs.append(att.o_proj(o.view(NH, GRP, ns, HD).permute(2, 0, 1, 3).reshape(1, ns, NQ * HD)))
            H = H + torch.cat(outs, 1)
            del outs, Kn, Vn, Ka, Va
            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                H[:, c0:c1] = H[:, c0:c1] + layer.mlp(layer.post_attention_layernorm(H[:, c0:c1]))
        return smax.amax(1)

    def _tiers(self, kv, info, S, lo, hi):
        """uint8 [36, hi-lo]: 2 = high tier, 1 = low tier, 0 = evicted. Assigned by rank of the importance
        (stable sort, so ties cannot change the counts), over all layers at once or per layer."""
        ids = [int(x) for x in info["input_ids"].reshape(-1)[:S].tolist()]
        start = 3 if ids and ids[0] == 151644 else 0  # skip "<|im_start|>user\n"
        rep = self.tok(REPEAT_TEXT + SUFFIX, add_special_tokens=False)["input_ids"]
        key = (kv[0][0].data_ptr(), S)
        cache = KVCompressor._score_cache if os.environ.get("KVT2_SCORE_CACHE") == "1" else {}
        if key not in cache:  # local experiments only: several codec instances share one scoring pass
            cache.clear()
            feed = rep + ids[start:]
            if os.environ.get("KVT2_TORCH_SCORE") == "1":
                cache[key] = self._score_torch(kv, feed, S)
            else:
                try:
                    cache[key] = self._score(kv, feed, S)
                except Exception:  # Triton unavailable: slow but equivalent torch path
                    cache[key] = self._score_torch(kv, feed, S)
        sm = cache[key][:, lo:hi].float()                                         # [36, Tm]
        flat = sm.reshape(1, -1) if self.tier_global else sm
        n = flat.shape[1]
        n_hi = int(round(self.tier * n))
        n_ev = min(n - n_hi, int(round(self.evict * n)))
        order = torch.argsort(flat, dim=1, descending=True, stable=True)
        rank_t = torch.full_like(flat, 1, dtype=torch.uint8)
        rank_t[:, :n_hi] = 2
        if n_ev:
            rank_t[:, n - n_ev:] = 0
        tmap = torch.empty_like(rank_t).scatter_(1, order, rank_t)
        return tmap.view_as(sm)

    # ------------------------------------------------------------------ helpers
    def _alloc(self, s, w, nbits):
        """Greedy reverse water-filling: integer bits [r] maximizing sum of w*s^2*(D[b]-D[b+1]) gains."""
        r = s.numel()
        g = (w * s * s)[:, None] * self.gain[None, :]          # [r, maxb], decreasing along b
        n = int(min(nbits, r * self.maxb))
        if n <= 0:
            return torch.zeros(r, dtype=torch.uint8, device=s.device)
        thr = torch.topk(g.flatten(), n).values[-1]
        take = g > thr
        extra = n - int(take.sum())
        if extra > 0:  # ties at the threshold: take them in index order (deterministic)
            tie = (g == thr).flatten().nonzero().flatten()[:extra]
            take = take.flatten()
            take[tie] = True
            take = take.view(r, self.maxb)
        return take.sum(1).to(torch.uint8)

    def _kweights(self, q, l):
        """Query energy met by each K PCA component: q [1, 32, W, 128] post-RoPE (pair energy is RoPE-invariant)."""
        e = q[0].float().pow(2).mean(1)                        # [32, 128]
        e = e[:, :HD // 2] + e[:, HD // 2:]                    # pair energy [32, 64]
        e = torch.cat([e, e], -1) / 2                          # isotropic within a RoPE pair
        e = e.view(NH, -1, HD).sum(1).reshape(-1)              # [1024] (sum over the 4 query heads of a group)
        V = self.Vb["k"][l].float()
        w = (V * V * e[:, None]).sum(0)                        # [r]
        return w / w.mean().clamp_min(1e-12)

    def _enc(self, x, kind, l, w, nbits, parts):
        V = self.Vb[kind][l].float()
        y = (x - self.mu[kind][l]) @ V                          # [T, r]
        m = y.mean(0).to(torch.bfloat16)
        s = y.std(0, unbiased=False).clamp_min(1e-6).to(torch.bfloat16)
        bits = self._alloc(s.float(), w, nbits)
        parts += [m.view(torch.uint8), s.view(torch.uint8), bits]
        z = (y - m.float()) / s.float()
        T = y.shape[0]
        for b in range(1, self.maxb + 1):
            idx = (bits == b).nonzero().flatten()
            if idx.numel() == 0:
                continue
            codes = torch.bucketize(z[:, idx].contiguous(), self.th[b]).to(torch.uint8).flatten()
            sh = 0
            for pw in _planes(b):
                parts.append(_pack((codes >> sh) & ((1 << pw) - 1), pw))
                sh += pw

    def _dec(self, rd, kind, l, T):
        V = self.Vb[kind][l].float()
        r = V.shape[1]
        m = rd(2 * r).clone().view(torch.bfloat16).float()
        s = rd(2 * r).clone().view(torch.bfloat16).float()
        bits = rd(r)
        y = m[None].expand(T, r).clone()
        for b in range(1, self.maxb + 1):
            idx = (bits == b).nonzero().flatten()
            if idx.numel() == 0:
                continue
            M = T * idx.numel()
            codes = torch.zeros(M, dtype=torch.uint8, device=V.device)
            sh = 0
            for pw in _planes(b):
                codes |= _unpack(rd(_nbytes(M, pw)), pw, M) << sh
                sh += pw
            y[:, idx] = m[idx] + s[idx] * self.lv[b][codes.long()].view(T, -1)
        return y @ V.t() + self.mu[kind][l]

    # ------------------------------------------------------------------ API
    @torch.no_grad()
    def compress(self, kv, queries, info):
        S = kv[0][0].shape[2]
        lo = min(self.sink, S)
        hi = max(lo, S - self.recent)
        parts = []
        raw = []
        pos = torch.arange(S, device=kv[0][0].device)
        tiers = None
        if (self.tier > 0 or self.evict > 0) and hi > lo and self.model is not None and self.tok is not None:
            tiers = self._tiers(kv, info, S, lo, hi)
        self.fallback = False
        if self.ec:
            try:
                return self._compress_ec(kv, queries, S, lo, hi, tiers)
            except Exception:  # e.g. out of memory: the Lloyd-Max path below (decompress dispatches on the header)
                self.fallback = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        for l, (k, v) in enumerate(kv):
            raw += [k[0, :, :lo], v[0, :, :lo], k[0, :, hi:], v[0, :, hi:]]
            if hi <= lo:
                continue
            kk = _rope(k[0, :, lo:hi].float(), -1, pos[lo:hi])          # [8, Tm, 128] pre-RoPE
            xk = kk.permute(1, 0, 2).reshape(hi - lo, D_IN)
            xv = v[0, :, lo:hi].float().permute(1, 0, 2).reshape(hi - lo, D_IN)
            mult = self.lay_bk[l] if self.lay_bk else 1.0
            wk = self._kweights(queries[l], l) if (self.kw and queries is not None) else \
                torch.ones(self.Vb["k"][l].shape[1], device=xk.device)
            wv = self.wv[l] if (self.vwt and self.wv is not None) else torch.ones_like(wk)
            if tiers is None:
                self._enc(xk, "k", l, wk, round(self.bk * mult * D_IN), parts)
                self._enc(xv, "v", l, wv, round(self.bv * mult * D_IN), parts)
                continue
            tm = tiers[l]
            parts.append(_pack(tm, 2))
            for t, bk, bv in ((2, self.bk_hi, self.bv_hi), (1, self.bk, self.bv)):
                idx = (tm == t).nonzero().flatten()
                if idx.numel() == 0:
                    continue
                self._enc(xk[idx], "k", l, wk, round(bk * mult * D_IN), parts)
                self._enc(xv[idx], "v", l, wv, round(bv * mult * D_IN), parts)
        rawt = torch.cat([t.reshape(-1) for t in raw]).contiguous() if raw else torch.zeros(0)
        buf = torch.cat([p.reshape(-1) for p in parts]) if parts else torch.zeros(0, dtype=torch.uint8)
        hdr = torch.tensor([S, lo, hi, round(self.bk * 1e4), round(self.bv * 1e4), 2 if tiers is not None else 0],
                           dtype=torch.int32)
        return {"h": hdr, "raw": rawt.to(torch.bfloat16), "b": buf}

    # ------------------------------------------------------------------ ECSQ path
    def _groups(self, tiers):
        """Coding groups of one layer, in stream order: (tier value or None, K budget, V budget)."""
        if tiers is None:
            return [(None, self.bk, self.bv)]
        return [(2, self.bk_hi, self.bv_hi), (1, self.bk, self.bv)]

    @torch.no_grad()
    def _compress_ec(self, kv, queries, S, lo, hi, tiers):
        E = self.ecsq
        dev = kv[0][0].device
        pos = torch.arange(S, device=dev)
        r = self.Vb["k"][0].shape[1]
        raw = []
        for l, (k, v) in enumerate(kv):
            raw += [k[0, :, :lo], v[0, :, :lo], k[0, :, hi:], v[0, :, hi:]]
        rawt = torch.cat([t.reshape(-1) for t in raw]).contiguous() if raw else torch.zeros(0)
        del raw
        hdr = torch.tensor([S, lo, hi, round(self.bk * 1e4), round(self.bv * 1e4), 2 if tiers is not None else 0, 1],
                           dtype=torch.int32)
        out = {"h": hdr, "raw": rawt.to(torch.bfloat16)}
        if hi <= lo:
            return out
        Tm = hi - lo
        tparts, Ms, KQs, CDs, CWs = [], [], [], [], []
        groups = self._groups(tiers)
        # kind-major: all K groups (layer, tier), then all V groups; one rANS stream per kind (bounded memory)
        for kind in ("k", "v"):
            syms, kids = [], []
            for l, (k, v) in enumerate(kv):
                if kind == "k":
                    x = _rope(k[0, :, lo:hi].float(), -1, pos[lo:hi]).permute(1, 0, 2).reshape(Tm, D_IN)
                    if self.kw and queries is not None:
                        wk = self._kweights(queries[l], l)
                        cw = torch.round(0.5 * torch.log2(wk.clamp_min(1e-12)) * E.nsub).clamp(-127, 127)
                    else:
                        cw = torch.zeros(r, device=dev)
                    CWs.append(cw.to(torch.int8))
                    ws = torch.exp2(cw / E.nsub)
                    if tiers is not None:
                        tparts.append(_pack(tiers[l], 2))
                else:
                    x = v[0, :, lo:hi].float().permute(1, 0, 2).reshape(Tm, D_IN)
                    ws = torch.ones(r, device=dev)
                for t, bk, bv in groups:
                    b = bk if kind == "k" else bv
                    xs = x if t is None else x[(tiers[l] == t).nonzero().flatten()]
                    n = xs.shape[0]
                    if n == 0:
                        Ms.append(torch.zeros(r, dtype=torch.bfloat16, device=dev))
                        KQs.append(torch.full((r,), 255, dtype=torch.uint8, device=dev))
                        CDs.append(torch.zeros((), dtype=torch.long, device=dev))
                        continue
                    y = (xs - self.mu[kind][l]) @ self.Vb[kind][l].float()   # [n, r]
                    del xs
                    m = y.mean(0).to(torch.bfloat16)
                    u = (y - m.float()) * ws
                    del y
                    cs = E.scale_code(u.pow(2).mean(0).sqrt())
                    cd = E.alloc(cs[None], float(round(b * D_IN)))[0]
                    kq = cs - cd - E.k_lo
                    cod = kq >= 0
                    ci = cod.nonzero().flatten()
                    if ci.numel():
                        kqc = kq[ci].clamp(max=E.NK - 1)
                        vq = u[:, ci] / torch.exp2(cd.float() / E.nsub)
                        kx = kqc[None].expand(n, -1)
                        syms.append(E.quantize(vq, kx).to(torch.int16).flatten())
                        kids.append(kx.to(torch.int16).flatten())
                        del vq, kx
                    del u
                    Ms.append(m)
                    KQs.append(torch.where(cod, kq.clamp(max=E.NK - 1), torch.full_like(kq, 255)).to(torch.uint8))
                    CDs.append(cd)
                del x
            if syms:
                w, n = E.encode(syms, kids)          # consumes (empties) the lists
            else:
                w = n = torch.zeros(0, dtype=torch.int16, device=dev)
            out["s" + kind], out["n" + kind] = w, n
        out["t"] = torch.cat(tparts) if tparts else torch.zeros(0, dtype=torch.uint8, device=dev)
        out["m"] = torch.stack(Ms)
        out["q"] = torch.stack(KQs)
        out["d"] = torch.stack(CDs).to(torch.int16)
        out["w"] = torch.stack(CWs)
        return out

    @torch.no_grad()
    def _decompress_ec(self, c):
        E = self.ecsq
        S, lo, hi = (int(x) for x in c["h"][:3])
        tiered = int(c["h"][5]) == 2
        dev = self.dev
        raw = c["raw"].to(dev)
        roff = [0]

        def rraw(n):
            t = raw[roff[0]:roff[0] + n]
            roff[0] += n
            return t

        nl = len(self.Vb["k"])
        r = self.Vb["k"][0].shape[1]
        Tm = hi - lo
        groups = self._groups(None if not tiered else True)
        if Tm > 0:
            tmaps = None
            if tiered:
                tb = c["t"].to(dev)
                nb = _nbytes(Tm, 2)
                tmaps = [_unpack(tb[l * nb:(l + 1) * nb], 2, Tm) for l in range(nl)]
            KQ = c["q"].to(dev).long()
            CD = c["d"].to(dev).long()
            M = c["m"].to(dev).float()
            CW = c["w"].to(dev).float()
            # group table in stream order: (layer, tier, kind) -> token indices, coded component ids
            gl = []
            g = 0
            idxs = {}
            for kind in ("k", "v"):                       # same kind-major order as _compress_ec
                for l in range(nl):
                    for t, _, _ in groups:
                        if (l, t) not in idxs:
                            idxs[(l, t)] = torch.arange(Tm, device=dev) if t is None else \
                                (tmaps[l] == t).nonzero().flatten()
                        ci = (KQ[g] != 255).nonzero().flatten()
                        gl.append((l, kind, idxs[(l, t)], ci, g))
                        g += 1
            sym = {}
            for kind in ("k", "v"):
                ks = [KQ[gg][ci].to(torch.int16).repeat(idx.numel()) for (l, kd, idx, ci, gg) in gl
                      if kd == kind and idx.numel() and ci.numel()]
                if ks:
                    kseq = torch.cat(ks)
                    sym[kind] = E.decode(c["s" + kind].to(dev), c["n" + kind].to(dev), kseq, kseq.numel())
                    del kseq
            soff = {"k": 0, "v": 0}
        pos = torch.arange(S, device=dev)
        out = []
        for l in range(nl):
            kh = rraw(NH * lo * HD).view(NH, lo, HD)
            vh = rraw(NH * lo * HD).view(NH, lo, HD)
            kt = rraw(NH * (S - hi) * HD).view(NH, S - hi, HD)
            vt = rraw(NH * (S - hi) * HD).view(NH, S - hi, HD)
            if Tm > 0:
                xs = {"k": torch.zeros(Tm, D_IN, device=dev), "v": torch.zeros(Tm, D_IN, device=dev)}
                for (gl_l, kind, idx, ci, gg) in gl:      # this layer's groups, in stream order
                    if gl_l != l or idx.numel() == 0:
                        continue
                    n = idx.numel()
                    y = M[gg][None].expand(n, r).clone()
                    if ci.numel():
                        nc = n * ci.numel()
                        s_ = sym[kind][soff[kind]:soff[kind] + nc].long().view(n, -1)
                        soff[kind] += nc
                        ws = torch.exp2(CW[l] / E.nsub) if kind == "k" else torch.ones(r, device=dev)
                        step = torch.exp2(CD[gg].float() / E.nsub)
                        y[:, ci] += E.dequant(s_, KQ[gg][ci][None]) * (step / ws[ci])[None]
                    xs[kind][idx] = y @ self.Vb[kind][l].float().t() + self.mu[kind][l]
                    del y
                xk, xv = xs["k"], xs["v"]
                p = pos[lo:hi]
                n = Tm
                if tiered:
                    keep = (tmaps[l] > 0).nonzero().flatten()
                    if keep.numel() < Tm:
                        xk, xv, p = xk[keep], xv[keep], p[keep]
                        n = keep.numel()
                xk = xk.view(n, NH, HD).permute(1, 0, 2)
                xv = xv.view(n, NH, HD).permute(1, 0, 2)
                km = _rope(xk.contiguous(), 1, p).to(torch.bfloat16)
                k = torch.cat([kh, km, kt], 1)
                v = torch.cat([vh, xv.to(torch.bfloat16), vt], 1)
            else:
                k, v = torch.cat([kh, kt], 1), torch.cat([vh, vt], 1)
            out.append((k[None].contiguous(), v[None].contiguous()))
        return out

    @torch.no_grad()
    def decompress(self, c):
        if c["h"].numel() > 6 and int(c["h"][6]) == 1:
            return self._decompress_ec(c)
        S, lo, hi = (int(x) for x in c["h"][:3])
        tiered = c["h"].numel() > 5 and int(c["h"][5]) == 2
        buf = c["b"].to(self.dev)
        raw = c["raw"].to(self.dev)
        off = [0]

        def rd(n):
            t = buf[off[0]:off[0] + n]
            off[0] += n
            return t

        roff = [0]

        def rraw(n):
            t = raw[roff[0]:roff[0] + n]
            roff[0] += n
            return t

        pos = torch.arange(S, device=self.dev)
        out = []
        for l in range(len(self.Vb["k"])):
            kh = rraw(NH * lo * HD).view(NH, lo, HD)
            vh = rraw(NH * lo * HD).view(NH, lo, HD)
            kt = rraw(NH * (S - hi) * HD).view(NH, S - hi, HD)
            vt = rraw(NH * (S - hi) * HD).view(NH, S - hi, HD)
            if hi > lo:
                Tm = hi - lo
                p = pos[lo:hi]
                if tiered:
                    tm = _unpack(rd(_nbytes(Tm, 2)), 2, Tm)
                    xk = torch.zeros(Tm, D_IN, device=self.dev)
                    xv = torch.zeros(Tm, D_IN, device=self.dev)
                    for t in (2, 1):
                        idx = (tm == t).nonzero().flatten()
                        if idx.numel() == 0:
                            continue
                        xk[idx] = self._dec(rd, "k", l, idx.numel())
                        xv[idx] = self._dec(rd, "v", l, idx.numel())
                    keep = (tm > 0).nonzero().flatten()
                    if keep.numel() < Tm:  # evicted tokens are dropped; the kept ones keep their positions
                        xk, xv, p = xk[keep], xv[keep], p[keep]
                        Tm = keep.numel()
                else:
                    xk = self._dec(rd, "k", l, Tm)
                    xv = self._dec(rd, "v", l, Tm)
                xk = xk.view(Tm, NH, HD).permute(1, 0, 2)
                xv = xv.view(Tm, NH, HD).permute(1, 0, 2)
                km = _rope(xk.contiguous(), 1, p).to(torch.bfloat16)
                k = torch.cat([kh, km, kt], 1)
                v = torch.cat([vh, xv.to(torch.bfloat16), vt], 1)
            else:
                k, v = torch.cat([kh, kt], 1), torch.cat([vh, vt], 1)
            out.append((k[None].contiguous(), v[None].contiguous()))
        return out

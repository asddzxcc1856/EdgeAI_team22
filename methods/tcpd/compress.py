"""tcpc = tcpb + per-head bit budgets from a retrieval-head profile (HEAD_BITS, docs/strategies_research.md §5.4.2):
the bits-per-vector budget of (layer, kv-head) h is budget * m_h, m = clamp((r / mean r) ** HB_POW, HB_MIN, HB_MAX)
(r = assets["rheads"] [36, 8], methods/sel/rheads.pt), renormalised per sample and tier so that sum_h m_h n_h = sum_h n_h
(n_h = coded vectors of head h: total bits unchanged). Only the encoder uses m: the per-head step codes it picks are
already side info, so the decoder and the stream format are tcpb's (no new side info). HEAD_BITS=False == tcpb.

tcpb = tcpa with a less launch-bound, sync-free, lower-memory coder: rANS per group of RANS_GROUP layers (K+V of
the group in one stream, decoded lazily: bounded memory), rANS steps replayed from captured CUDA graphs, batched
triangular solves in the predictor (cuSOLVER cholesky_solve loops over matrices), the per-layer structure (kept
tokens, availability patterns, coded-component counts) computed up front with ~3 host syncs per layer instead of ~6
per head (_plan), predictions as one rows x patterns GEMM instead of a per-row gather of the pattern solves, and no
per-head host syncs in AM. Same model / quantizer / predictor / AM as tcpa (also SCORER="union"); streams differ
only by float rounding in the predictor (rare one-bin flips: decoded rel-diff ~2e-5, bytes +0.002%) and the
per-group stream layout.

tcpa = tcp + attention-matching compaction (AM, from methods/tc): before encoding, the kept entries' K (RoPE'd) and V
are optimized in place per (layer, head) with Adam so attention outputs and log-mass over probe queries match the full
cache (options AM_*, AM_SELFQ, SELFQ_GEN/SELFQ_W self-study probes). Optional chunked KVzip scoring (SCORER="chunk",
CHUNK_SZ, CHUNK_PREV, AGG, REPEAT_TEXT2; from methods/tc). Single assets.pt: tc basis (Fk, Fv, mk, mv) + the
predictor factor model (pc_d, pc_U, pc_ev).

tcp = tce + predictive (conditional) coding across heads and from K to V.

Within each layer, K heads are coded in order 0..7: head h's kept vectors (tc y-space) get a linear MMSE prediction from
the already-decoded K vectors of the same token in heads < h that kept it; then V heads in order, predicted from the
decoded K of all heads that kept the token plus decoded V of heads < h. The residual is coded with tce's ECSQ (per-group
mean / scale / step side info as in tce). The predictor is the posterior mean of a rank-R factor model of the joint
2048-d (8 x K, 8 x V) y-space covariance (calibration, assets.pt pc_*): pred_t = d_t U_t M^-1 sum_b U_b^T D_b^-1 x_b,
M = diag(1/ev) + sum_b U_b^T D_b^-1 U_b, D_b = psi_b + noise_b / d_b^2 (noise = model quantization MSE of the decoded
inputs, from the integer scale/step codes). Encoder and decoder run the same routine, so predictions match exactly.

tce = tc with entropy-coded scalar quantization (ECSQ) instead of Lloyd-Max + integer water-filling + bit packing.

Per (layer, kv-head): per-component mean (fp16) and scale code (int16, log2 grid), one step code (int16). Coefficients
y - mean are quantized with a uniform dead-zone quantizer of that step and coded with an exact interleaved rANS coder
(pure torch, lane-parallel) under static quantized-Gaussian models selected by the integer scale/step ratio; the step
is the finest whose model rate meets K_BUDGET / V_BUDGET bits per vector (continuous allocation across components;
components with sigma/step < 2^(K_LO/NSUB) are not coded). Reconstruction = model bin centroids. Token selection and
transforms are identical to tc.

Query-agnostic KV compression: KVzip-style token selection + learned transform coding.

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
KEEP = 0.16
K_BUDGET = 160       # bits per kept K vector (model rate; actual coded size is reported)
V_BUDGET = 160
LEN_ALPHA = 0.0       # budgets scale by (LEN_REF / S) ** LEN_ALPHA (short contexts are cheap in the pooled ratio)
LEN_REF = 16000
B_MAX = 384
KEEP_ALPHA = 0.0      # keep fractions scale by (LEN_REF / S) ** KEEP_ALPHA, capped at KEEP_MAX in total
KEEP_MAX = 0.5
HEAD_BITS = False     # per-(layer, kv-head) budgets from assets["rheads"] (retrieval importance r [36, 8]):
HB_POW = 0.5          #   bits per vector of head h = budget * m_h, m = clamp((r / mean r) ** HB_POW, HB_MIN, HB_MAX),
HB_MIN = 0.5          #   renormalised per sample / tier so the coded-vector-weighted mean of m is 1 (same total bits)
HB_MAX = 2.5
HB_WHICH = "kv"       # "k" | "v" | "kv": which of K/V get per-head budgets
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
AM_KEYS = True        # optimize keys (else values only)
REFIT_V = False       # re-solve kept V (ridge LS) so attention outputs of reconstruction queries match the full cache
REFIT_NQ = 1024       # sampled reconstruction positions (x4 query heads per kv head)
REFIT_RIDGE = 1e-3    # ridge weight (relative to mean diag of W^T W), shrinks toward the original V
REFIT_MAXN = 6144     # skip heads keeping more tokens than this (dense heads)
LAYER_CAP = 1.0       # max kept fraction per (layer, head); excess entries of dense heads are dropped
VNORM = 0.0           # importance *= ||v||^VNORM (value-norm aware selection)
TIERS = None          # e.g. [(0.05, 256, 256), (0.10, 96, 96)]: (fraction of entries, K bits, V bits), most important
                      # first; None = [(KEEP, K_BUDGET, V_BUDGET)]
N_RAW = 1             # first tokens stored raw in bf16 (attention sink)
N_SINK = 4
KEEP_LAST = 16
CHUNK = 2048
SCORE_SUB = 256
N_QCOMP = 1
ASSETS = "assets.pt"
THETA = 0.0           # ECSQ dead-zone: q = floor(|v| + 1/2 - THETA)
K_LO = -48            # components with sigma/step < 2^(K_LO/NSUB) are not coded
LANE_T = 4096         # rANS symbols per lane
PC_RANK = 384         # rank of the predictor factor model used (<= stored rank)
PC_KX = True          # predict K of head h from decoded K of heads < h (same token, kept)
PC_PCHUNK = 128       # availability patterns per batched Cholesky + triangular-solve call (fixed: encoder == decoder)
DK_FIX = False        # model quantization MSE (predictor noise) from the model bin probabilities instead of the rANS
                      #   frequencies (whose +1 floor on ~2*TAIL*sigma/step tail symbols makes it negative for sigma/step > 1.3)
ES = False            # equal-slope steps: per component, the table k (sigma/step at the head step) is remapped to
ES_A = 1.0            #   k' = argmin_j Dn(j) r(k)^2 + ES_A ln2/6 H(j) (coarser step 2^((k-k')/NSUB), or skipped):
                      #   at low sigma/step a shared step over-spends; decoder-computable from side info
PC_VAT = False        # variance-adaptive tables: per (token, comp) rANS table shifted by the factor model's predicted
VAT_A = 1.0           #   residual variance for the token's availability pattern (relative to the head's mean);
VAT_MAX = 48          #   decoder-computable from masks + side info (no new side info); shift clamp (1/NSUB octave)
PC_PRED_ELEMS = 1 << 24   # rows x patterns x 128 fp32 elements per prediction GEMM chunk (64 MiB)
PC_V = "kx"           # V predictor inputs: "kx" (K of all kept heads + V of heads < h), "x" (V of heads < h), "k" (own K), "none"
REPEAT_TEXT = "\n\nRepeat the previous context exactly."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SCORER = "kvzip"      # "kvzip": one repeat pass over the whole context, softmax over the whole cache (default)
                      # "chunk": official-KVzip chunking (methods/sel): per-chunk repeat prompts, scoring softmax over
                      #   sink + own chunk + feed; AM/REFIT probe queries are sampled from the chunk passes
                      # "union": both passes; score = max of the two global percentile ranks (kvzip max, chunk AGG);
                      #   AM/REFIT probe queries come from the kvzip pass (methods/tc, selection agent §5.4.1)
CHUNK_SZ = 2000       # chunk scorer: context tokens per chunk
CHUNK_PREV = 8        # chunk scorer: tokens of the previous chunk quoted in the chunk prompt
AGG = "max"           # chunk scorer: "max" | "mean" (sum) of attention over reconstruction queries
REPEAT_TEXT2 = "\n\nRepeat the part of the previous context exactly, starting with"
# (sel__chmeans64 = SCORER "chunk", AGG "mean", N_SINK 64)
# ----------------
# ---- ECSQ codec (same as tools/ecsq.py) ----
NSUB = 16             # log2 grid for scales / steps: 1/NSUB octave
RANS_PB = 16
RANS_M = 1 << RANS_PB
RANS_GRAPH = True     # replay rANS steps from a captured CUDA graph (identical results; far fewer host launches)
RANS_UNROLL = 64      # steps per captured graph (LANE_T must be a multiple for full use)
RANS_GROUP = 12       # layers per rANS stream (K and V symbols of the group in one stream; bounds memory, decoded lazily)
TAIL = 16.0           # model support: |q| <= TAIL * sigma / step
K_HI = 104            # finest step: sigma / step <= 2^(K_HI / NSUB)

N_LAYERS, N_KV, N_Q, HD = 36, 8, 32, 128
GRP = N_Q // N_KV


def _rope_cs(pos, inv_freq):
    f = pos.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def _rot_half(x):
    return torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1)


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



def _pct_rank(x):
    """-> global percentile rank of every entry (0 = lowest score, 1 = highest), same shape"""
    f = x.float().flatten()
    rk = torch.empty_like(f)
    rk[torch.argsort(f)] = torch.arange(f.numel(), device=f.device, dtype=torch.float32) / f.numel()
    return rk.view_as(x)


class _Cusolver:
    """Scope cuSOLVER for CUDA linalg. MAGMA's batched routines allocate their pointer arrays with raw cudaMalloc
    and abort the process (assert, not an exception) when the caching allocator holds the free memory; cuSOLVER
    workspaces go through PyTorch's allocator."""

    def __enter__(self):
        self.prev = torch.backends.cuda.preferred_linalg_library()
        torch.backends.cuda.preferred_linalg_library("cusolver")

    def __exit__(self, *a):
        torch.backends.cuda.preferred_linalg_library(self.prev)


class _ECSQ:
    def __init__(self, dev, theta=THETA, nsub=NSUB, k_lo=K_LO, k_hi=K_HI, tail=TAIL, lane_t=LANE_T):
        self.dev, self.theta, self.nsub, self.k_lo, self.k_hi, self.T = dev, theta, nsub, k_lo, k_hi, lane_t
        ks = torch.arange(k_lo, k_hi + 1, dtype=torch.float64)
        r = 2.0 ** (ks / nsub)                                               # [NK]
        Q = torch.ceil(tail * r + 0.5).long()
        Qm = int(Q.max())
        A = 2 * Qm + 1
        q = torch.arange(-Qm, Qm + 1, dtype=torch.float64)                   # [A]
        aq = q.abs()
        lo = torch.where(aq == 0, torch.zeros_like(aq), aq - 0.5 + theta)    # |v| interval of each |q|
        hi = aq + 0.5 + theta
        sup = aq[None] <= Q[:, None].double()                                # [NK, A]
        last = aq[None] == Q[:, None].double()
        hi = torch.where(last, torch.full_like(hi[None].expand_as(sup), float("inf")), hi[None].expand_as(sup).clone())
        lo = lo[None].expand_as(sup)
        a, b = lo / r[:, None], hi / r[:, None]                              # in sigma units
        tail_ = lambda x: 0.5 * torch.erfc(x / math.sqrt(2))                 # P(Z > x)
        p = tail_(a) - tail_(b)                                              # one-sided bin mass
        p = torch.where(aq[None] == 0, 1 - 2 * tail_(b), p)                  # q = 0 bin is two-sided
        p = torch.where(sup, p.clamp_min(0), torch.zeros_like(p))
        p = p / p.sum(1, keepdim=True)
        phi = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
        pm = torch.where(aq[None] == 0, torch.ones_like(p), p)
        cen = r[:, None] * (phi(a) - phi(b)) / pm.clamp_min(1e-300)                # E[Z | a < Z < b] * r
        mid = torch.where(torch.isinf(hi), lo + 0.5, (lo + hi) / 2)
        cen = torch.where((p > 1e-12) & (aq[None] > 0), cen, mid)
        cen = torch.where(aq[None] == 0, torch.zeros_like(cen), cen) * torch.sign(q)[None]
        nsup = sup.sum(1, keepdim=True)
        f = torch.where(sup, torch.floor(p * (RANS_M - nsup).double()) + 1, torch.zeros_like(p)).long()
        f[torch.arange(len(ks)), p.argmax(1)] += RANS_M - f.sum(1)                # exact total M
        assert bool((f.sum(1) == RANS_M).all()) and bool((f[sup] >= 1).all())
        cum = torch.cumsum(f, 1) - f
        self.H = (-(p * torch.log2(f.clamp_min(1).double() / RANS_M)) * sup).sum(1).float()   # expected bits / symbol
        self.NK, self.A, self.Qm = len(ks), A, Qm
        lut = torch.repeat_interleave(torch.arange(A).repeat(len(ks)), f.flatten())      # [NK * M]
        self.freq = f.flatten().to(dev)
        self.cum = cum.flatten().to(dev)
        self.lut = lut.to(torch.int16).to(dev)
        self.rec = cen.float().flatten().to(dev)
        self.Q = Q.to(dev)
        self.Hd = self.H.to(dev)
        self.pmod = p.float().to(dev)                                        # model bin probabilities [NK, A]
        Dn = 1 - (p * cen ** 2).sum(1) / r ** 2                              # model MSE / sigma^2 per table
        kmap = torch.arange(len(ks))
        if ES:
            lam = ES_A * math.log(2) / 6
            for i in range(len(ks)):
                best, bj = r[i] ** 2, -1                                     # skip: D = sigma^2, R = 0
                for j in range(0, min(i + 9, len(ks))):
                    J = Dn[j] * r[i] ** 2 + lam * self.H[j].double()
                    if J < best - 1e-12:
                        best, bj = J, j
                kmap[i] = bj
        self.kmap = kmap.to(dev)                                             # table index -> remapped (-1: skip)
        self.Hm = torch.where(kmap >= 0, self.H[kmap.clamp_min(0)], torch.zeros(())).to(dev)   # rate per table

    graph_err = ""

    @staticmethod
    def _run_steps(step, n, dev):
        """Call step() n times. step() only updates persistent state tensors in place (the step index included), so
        on CUDA a graph of RANS_UNROLL steps is captured once and replayed: same kernels and results as eager, ~1 host
        launch per RANS_UNROLL steps instead of ~15 per step (the coder was launch-bound)."""
        U = RANS_UNROLL
        if dev.type != "cuda" or not RANS_GRAPH or n < 2 * U:
            for _ in range(n):
                step()
            return
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                                         # warm-up (real progress), as capture requires
            for _ in range(U):
                step()
        torch.cuda.current_stream().wait_stream(side)
        done = U
        g = torch.cuda.CUDAGraph()
        side.wait_stream(torch.cuda.current_stream())
        try:                                                                  # (torch.cuda.graph() would gc.collect() and
            with torch.cuda.stream(side):                                     #  empty the allocator cache on every capture)
                g.capture_begin()
                try:
                    for _ in range(U):                                        # recorded, not executed
                        step()
                finally:
                    g.capture_end()
        except Exception as e:                                                # fall back to eager steps (state untouched:
            g = None                                                          #  captured kernels are not executed)
            _ECSQ.graph_err = f"{type(e).__name__}: {str(e)[:300]}"
        torch.cuda.current_stream().wait_stream(side)
        if g is not None:
            while done + U <= n:
                g.replay()
                done += U
            torch.cuda.synchronize()
            del g
        for _ in range(n - done):
            step()

    # ---------------------------------------------------------------- quantizer / allocation
    def scale_code(self, s):
        """float scale -> int code (log2 grid)"""
        return torch.round(torch.log2(s.clamp_min(2.0 ** -20)) * self.nsub).long()

    def alloc(self, cs, budget):
        """cs [G, C] long scale codes, budget bits per vector (float or [G]) -> cd [G] long step codes: the finest step
        whose model rate sum_c H(cs - cd) <= budget (components with k < K_LO cost 0)"""
        G = cs.shape[0]
        bud = torch.as_tensor(budget, dtype=torch.float32, device=cs.device).expand(G)
        cmin = cs.max(1).values - self.k_hi                                   # finest allowed (all k <= K_HI)
        cmax = cs.max(1).values - self.k_lo + 1                               # everything skipped
        nc = self.k_hi - self.k_lo + 2                                       # = max(cmax - cmin) + 1 (no host sync)
        cand = cmin[:, None] + torch.arange(nc, device=cs.device)[None]      # [G, nc]
        out = torch.empty(G, dtype=torch.long, device=cs.device)
        for g0 in range(0, G, 64):
            kk = cs[g0:g0 + 64, :, None] - cand[g0:g0 + 64, None, :] - self.k_lo     # table index
            h = torch.where(kk >= 0, self.Hm[kk.clamp(0, self.NK - 1)], torch.zeros((), device=cs.device))
            R = h.sum(1)                                                     # [g, nc], decreasing in cd
            ok = R <= bud[g0:g0 + 64, None]
            first = torch.where(ok.any(1), ok.float().argmax(1), torch.full_like(ok[:, 0], nc - 1, dtype=torch.long))
            out[g0:g0 + 64] = cand[g0:g0 + 64].gather(1, first[:, None])[:, 0]
        return out

    def kk(self, cs, cd):
        """scale codes cs, step codes cd (broadcastable) -> (table k' (long, < 0: not coded), coded mask,
        per-component step code cd + offset)"""
        k = cs - cd - self.k_lo
        k2 = torch.where(k >= 0, self.kmap[k.clamp(0, self.NK - 1)], torch.full_like(k, -1))
        cm = k2 >= 0
        return k2, cm, cd + torch.where(cm, k - k2, torch.zeros_like(k))

    def quantize(self, v, k):
        """v float (u / step), k long table index (>= 0) -> symbol ids (long)"""
        q = torch.floor(v.abs() + 0.5 - self.theta).clamp_min(0)
        q = torch.minimum(q, self.Q[k].to(q.dtype)) * torch.sign(v)
        return q.long() + self.Qm

    def dequant(self, sym, k):
        return self.rec[k * self.A + sym]

    def cost_bits(self, sym, k):
        return (RANS_PB - torch.log2(self.freq[k * self.A + sym].float())).sum()

    # ---------------------------------------------------------------- rANS
    def encode(self, sym, k):
        """sym, k [N] (int16 or long) -> (words int16, counts int16 [L]); N must be known to the decoder.
        Symbol i goes to lane i % L at step i // L (row t of a [T, L] layout = one parallel step)."""
        dev = sym.device
        N = sym.numel()
        T = self.T
        Ln = max(1, -(-N // T))
        flat = torch.full((T * Ln,), self.Qm, dtype=torch.int32, device=dev)  # pad: symbol 0 of table 0
        flat[:N] = k
        flat[:N].mul_(self.A).add_(sym)
        flat = flat.view(T, Ln)
        x = torch.full((Ln,), 1 << 16, dtype=torch.long, device=dev)
        cnt = torch.zeros(Ln, dtype=torch.long, device=dev)
        out = torch.zeros(Ln * (T + 1), dtype=torch.int16, device=dev)       # words - 32768
        base = torch.arange(Ln, device=dev) * (T + 1)
        tt = torch.full((1,), T - 1, dtype=torch.long, device=dev)
        freq, cum = self.freq, self.cum

        def step():                                                          # t = T-1 .. 0
            fi = flat.index_select(0, tt).view(-1)
            f = freq[fi]
            emit = x >= (f << 16)
            out.index_put_((base + cnt,), ((x & 0xFFFF) - 32768).to(torch.int16))   # overwritten later if no emit
            cnt.add_(emit)
            xs = torch.where(emit, x >> 16, x)
            x.copy_((xs // f) * RANS_M + xs % f + cum[fi])
            tt.sub_(1)
        self._run_steps(step, T, dev)
        del flat
        out = out.view(Ln, T + 1)
        # per lane: [x >> 16, x & 0xFFFF, words reversed (= decode order)], assembled in lane chunks
        pieces = []
        j = torch.arange(T + 1, device=dev)[None]
        j3 = torch.arange(T + 3, device=dev)[None]
        for a in range(0, Ln, 2048):
            c = cnt[a:a + 2048]
            xx = x[a:a + 2048]
            w = out[a:a + 2048].gather(1, (c[:, None] - 1 - j).clamp_min(0))
            w = torch.cat([((xx >> 16) - 32768).to(torch.int16)[:, None], ((xx & 0xFFFF) - 32768).to(torch.int16)[:, None],
                           w], 1)
            pieces.append(w[j3 < (c + 2)[:, None]])
        return torch.cat(pieces), (cnt + 2 - 32768).to(torch.int16)

    def decode(self, stream, counts, k, N):
        dev = k.device
        T = self.T
        Ln = counts.numel()
        tot = counts.long() + 32768
        words = stream.to(torch.int32) + 32768
        off = torch.cumsum(tot, 0) - tot
        kp = torch.zeros(T * Ln, dtype=torch.int16, device=dev)
        kp[:N] = k.to(torch.int16)
        kp = kp.view(T, Ln)
        last = words.numel() - 1
        out = torch.empty(T, Ln, dtype=torch.int16, device=dev)
        words = words.long()
        x = (words[off] << 16) | words[off + 1]
        ptr = off + 2
        tt = torch.zeros(1, dtype=torch.long, device=dev)
        lut, freq, cum, A = self.lut, self.freq, self.cum, self.A

        def step():
            kt = kp.index_select(0, tt).view(-1).long()
            slot = x & (RANS_M - 1)
            s = lut[kt * RANS_M + slot].long()
            fi = kt * A + s
            xn = freq[fi] * (x >> 16) + slot - cum[fi]
            need = xn < (1 << 16)
            w = words[ptr.clamp(max=last)]
            x.copy_(torch.where(need, (xn << 16) | w, xn))
            ptr.add_(need)
            out.index_copy_(0, tt, s.to(torch.int16).view(1, -1))
            tt.add_(1)
        self._run_steps(step, T, dev)
        self.last_state_ok = bool((x == (1 << 16)).all())
        return out.flatten()[:N]


class KVCompressor:
    query_window = AM_SELFQ if (AM and AM_SELFQ) else 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.last_stats = None
        dev = next(model.parameters()).device if model is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ASSETS)
        if not os.path.exists(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tcpd", ASSETS)
        if not os.path.exists(path):
            path = os.environ.get("TC_ASSETS", path)
        a = torch.load(path, map_location=dev)
        self.F = {"k": a["Fk"].float(), "v": a["Fv"].float()}            # [36, 8, 128, 128]: y = F (x - mu)
        with _Cusolver():
            self.G = {t: torch.linalg.inv(self.F[t].double()).float() for t in "kv"}
        self.mu = {"k": a["mk"].float(), "v": a["mv"].float()}           # [36, 8, 128]
        theta = float(getattr(getattr(model, "config", None), "rope_theta", 1000000.0))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD))
        self.ecsq = _ECSQ(dev, theta=THETA, nsub=NSUB, k_lo=K_LO, k_hi=K_HI, tail=TAIL, lane_t=LANE_T)
        E = self.ecsq
        fq = E.pmod if DK_FIX else E.freq.view(E.NK, E.A).float() / RANS_M  # (rANS freqs: tails inflated)
        rr = torch.exp2((torch.arange(E.NK, device=dev) + E.k_lo).float() / E.nsub)
        self.DK = (rr ** 2 - (fq * E.rec.view(E.NK, E.A) ** 2).sum(1)).clamp_min(1e-6)   # model MSE / step^2
        pa = {"U": a["pc_U"], "ev": a["pc_ev"], "d": a["pc_d"]}
        self.head_r = a["rheads"].float() if "rheads" in a else None        # [36, 8] retrieval-head profile
        assert self.head_r is not None or not HEAD_BITS, "HEAD_BITS needs assets['rheads']"
        del a
        R = min(PC_RANK, int(pa["U"].shape[-1]))
        self.pcU = pa["U"][..., :R].float()                                # [36, 2048, R]
        self.pcev = pa["ev"][:, :R].float()                                # [36, R]
        self.pcd = pa["d"].float()                                         # [36, 2048]
        self.pcpsi = (1 - (self.pcU ** 2 * self.pcev[:, None]).sum(-1)).clamp_min(1e-4)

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

    def _am(self, kv, Qc, keep, S, T, nraw, extra=None, qpos=None):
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
        l0s, l1s, v0s, v1s, acts = [], [], [], [], []
        try:
            for li in range(N_LAYERS):
                Q = Qc[li]                                                    # [nq, 32, 128] RoPE'd at qpos
                Qp = Q * cos0[:, None] - _rot_half(Q) * sin0[:, None]
                Q = (Qp * cos1[:, None] + _rot_half(Qp) * sin1[:, None]).view(nq, N_KV, GRP, HD)
                q = Q.permute(1, 0, 2, 3).reshape(N_KV, nq * GRP, HD).contiguous()   # [8, n, 128]
                K = kv[li][0][0].float()                                      # [8, S, 128]
                V = kv[li][1][0].float()
                cnt = keep[li].sum(-1) * (keep[li].sum(-1) <= AM_MAXT)        # [8]; dense heads skipped (cnt 0)
                cl = cnt.tolist()                                             # the layer's only host sync
                Tm = max(cl)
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
                    negm = torch.zeros(N_KV, 1, Tm, device=dev).masked_fill(~valid[:, None, :] & (cnt > 0)[:, None, None],
                                                                            float("-inf"))

                def loss_on(sel, norm):
                    Ck = Ck0 + sk * dk * free
                    Cv = Cv0 + sv * dv * free
                    lgc = torch.matmul(q[:, sel], Ck.transpose(1, 2)) * scale + negm
                    o = torch.matmul(torch.softmax(lgc, -1), Cv)
                    e = ((o - O[:, sel]) ** 2).sum(-1).mean(-1) / norm
                    m = ((torch.logsumexp(lgc, -1) - lse[:, sel]) ** 2).mean(-1)
                    per = (e + AM_LAM * m) * act
                    return per.sum(), per.detach()

                with torch.inference_mode(False), torch.enable_grad():   # INFMODE_FIX: grader may use inference_mode
                    q, O, lse, Ck0, Cv0, free, act, negm, sk, sv, on, onv, ti, vi = (
                        t.clone() for t in (q, O, lse, Ck0, Cv0, free, act, negm, sk, sv, on, onv, ti, vi))
                    dk = torch.zeros_like(Ck0, requires_grad=True)
                    dv = torch.zeros_like(Cv0, requires_grad=True)
                    opt = torch.optim.Adam([dk, dv] if AM_KEYS else [dv], lr=AM_LR)
                    for it in range(AM_IT):
                        opt.zero_grad(set_to_none=True)
                        L, per = loss_on(ti, on)
                        if it == 0:                                           # stats: no host sync here
                            l0s.append(per)
                            with torch.no_grad():
                                v0s.append(loss_on(vi, onv)[1])
                        L.backward()
                        opt.step()
                with torch.no_grad():
                    acts.append(act > 0)
                    l1s.append(loss_on(ti, on)[1])
                    v1s.append(loss_on(vi, onv)[1])
                    Ck = (Ck0 + sk * dk * free).to(kv[li][0].dtype)
                    Cv = (Cv0 + sv * dv * free).to(kv[li][1].dtype)
                    for h in range(N_KV):
                        c = cl[h]
                        if c:
                            kv[li][0][0, h, order[h, :c]] = Ck[h, :c]
                            kv[li][1][0, h, order[h, :c]] = Cv[h, :c]
                del dk, dv, opt, O, lse, q, K, V
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        if acts:                                                              # per optimized (layer, head) losses
            am_ = torch.cat(acts)
            l0s, l1s, v0s, v1s = [torch.cat(x)[am_].tolist() if x else [] for x in (l0s, l1s, v0s, v1s)]
        mean = lambda x: round(sum(x) / max(len(x), 1), 4)
        return dict(am_train0=mean(l0s), am_train1=mean(l1s), am_val0=mean(v0s), am_val1=mean(v1s))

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
                    with _Cusolver():
                        L = torch.linalg.cholesky(A)
                        Vn = torch.cholesky_solve(rhs, L)
                except RuntimeError:
                    continue
                kv[li][1][0, h, I] = Vn.to(kv[li][1].dtype)
                nfit += 1
                del W, A, O, rhs, Vn
        return nfit

    # ------------------------------------------------------------------ coding
    def _encode(self, getX, which, keep_tc, budget):
        """getX(li) -> [8, S, 128] fp32 (pre-RoPE K or V); keep_tc [36, 8, S] -> dict"""
        assert not ES, "ES needs the predictive coder"
        dev = keep_tc.device
        E = self.ecsq
        mean = torch.zeros(N_LAYERS, N_KV, HD, device=dev)
        var = torch.zeros_like(mean)
        for li in range(N_LAYERS):
            Y = torch.matmul(getX(li) - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))   # [8, S, 128]
            m = keep_tc[li][..., None].float()
            n = m.sum(1).clamp_min(1)
            mu = (Y * m).sum(1) / n
            var[li] = (((Y - mu[:, None]) ** 2) * m).sum(1) / n
            mean[li] = mu
            del Y
        mean16 = mean.half()
        cs = E.scale_code(var.sqrt())                                          # [36, 8, 128]
        bl = budget if isinstance(budget, (list, tuple)) else [budget] * N_LAYERS
        bud = torch.tensor([float(x) for x in bl], device=dev)[:, None].expand(N_LAYERS, N_KV).reshape(-1)
        cd = E.alloc(cs.view(-1, HD), bud).view(N_LAYERS, N_KV)
        kk = cs - cd[..., None] - E.k_lo                                       # model index, < 0: not coded
        syms, ks = [], []
        for li in range(N_LAYERS):
            sel = keep_tc[li][:, :, None] & (kk[li] >= 0)[:, None, :]
            if not bool(sel.any()):
                continue
            Y = torch.matmul(getX(li) - self.mu[which][li][:, None], self.F[which][li].transpose(1, 2))
            step = torch.exp2(cd[li].float() / E.nsub)
            Vq = (Y - mean16[li].float()[:, None]) / step[:, None, None]
            del Y
            k = kk[li][:, None, :].expand_as(sel)[sel]
            syms.append(E.quantize(Vq[sel], k).to(torch.int16))
            ks.append(k.to(torch.int16))
            del Vq, sel
        if syms:
            w, n = E.encode(torch.cat(syms), torch.cat(ks))
        else:
            w = n = torch.zeros(0, dtype=torch.int16, device=dev)
        return {"m": mean16, "c": cs.to(torch.int16), "d": cd.to(torch.int16), "w": w, "n": n}

    def _kseq(self, c16, d16, keep_tc, l0, l1):
        """table indices (int16) of the coded symbols of layers l0..l1-1 in stream order (layer, head, token, comp),
        from the side info (scale codes c [36, 8, 128], step codes d [36, 8]) and the kept mask"""
        E = self.ecsq
        kk = E.kk(c16[l0:l1].long(), d16[l0:l1].long()[..., None])[0].view(-1, HD)   # [(layers x heads), 128]
        ok = kk >= 0
        ncs = ok.sum(-1).tolist()
        cnts = keep_tc[l0:l1].sum(-1).flatten().tolist()
        vals = kk[ok].to(torch.int16).split(ncs)                             # coded comps' tables per (layer, head)
        pieces = [v.repeat(n) for v, n in zip(vals, cnts) if n and v.numel()]  # token-major: (token, comp)
        return torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.int16, device=kk.device)

    def _decode_stream(self, ek, ev, keep_tc, g):
        """symbols of layer group g -> (K symbols, V symbols) in stream order"""
        l0, l1 = g * RANS_GROUP, min(N_LAYERS, (g + 1) * RANS_GROUP)
        kk = self._kseq(ek["c"], ek["d"], keep_tc, l0, l1)
        kv_ = self._kseq(ev["c"], ev["d"], keep_tc, l0, l1)
        nk = kk.numel()
        if nk + kv_.numel() == 0:
            return kk, kv_
        s = self.ecsq.decode(ek["w"][g], ek["n"][g], torch.cat([kk, kv_]), nk + kv_.numel())
        return s[:nk], s[nk:]

    # ------------------------------------------------------------------ predictive coding
    def _plan(self, li, mt, sides=None):
        """Host-side structure of layer li's 16 chains (K heads 0..7, V heads 0..7) from the kept mask mt [8, S], with
        ~3 host syncs per layer instead of several per head (each sync stalls the queue; very costly on a shared GPU):
        kept token indices per head, per chain the availability-pattern ids and row -> pattern index (exactly what
        torch.unique gave per chain: sorted codes, source j of the chain's stacked sources = bit j), and the coded
        component count per head (decoder: from the side info `sides` = (K dict, V dict)).
        -> {"n": [8], "k"/"v": [(t, pids, inv, P)] * 8, "nc": {"k": [8], "v": [8]} (decoder)}"""
        dev = mt.device
        nz = mt.nonzero()                                                    # [n_tot, 2] (head, token), head-major
        hd, tk = nz[:, 0], nz[:, 1]
        sh = torch.arange(N_KV, device=dev)[:, None]
        bits = mt.long() << sh                                               # head j -> bit j
        pre = torch.cumsum(bits, 0) - bits                                   # heads < h
        ck = pre if PC_KX else torch.zeros_like(pre)
        if PC_V == "kx":                                                     # V heads < h: bits 0..h-1, all K: h..h+7
            cv = pre + (bits.sum(0)[None] << sh)
        elif PC_V == "x":
            cv = pre
        elif PC_V == "k":
            cv = mt.long()
        else:
            cv = torch.zeros_like(pre)
        keys = torch.cat([(hd << 24) | ck[hd, tk], ((hd + N_KV) << 24) | cv[hd, tk]])
        pids, inv = torch.unique(keys, return_inverse=True)
        host = [mt.sum(-1), torch.bincount(pids >> 24, minlength=2 * N_KV)]
        if sides is not None:
            for sd in sides:
                host.append(self.ecsq.kk(sd["c"][li].long(), sd["d"][li].long()[:, None])[1].sum(-1))
        host = torch.cat(host).tolist()
        cnts, pc = host[:N_KV], host[N_KV:3 * N_KV]
        pids = pids & ((1 << 24) - 1)
        out = {"n": cnts}
        ntot = sum(cnts)
        po = 0
        for wi, w in enumerate("kv"):
            ro = wi * ntot
            lst = []
            for h in range(N_KV):
                n, P = cnts[h], pc[wi * N_KV + h]
                lst.append((tk[ro - wi * ntot:ro - wi * ntot + n], pids[po:po + P], inv[ro:ro + n] - po, P))
                ro += n
                po += P
            out[w] = lst
        if sides is not None:
            out["nc"] = {"k": host[3 * N_KV:4 * N_KV], "v": host[4 * N_KV:5 * N_KV]}
        return out

    def _pat_mats(self, li, tb, G, pids, P, m, dev):
        """per availability pattern: Cholesky of M_p and W1 = L_p^-1 Ut^T (shared by prediction and variance, so the
        encoder's chain and the decoder's pre-pass get bit-identical numbers) -> [(p0, p1, Lc, W1)], Ut [128, R]"""
        U, d, ev = self.pcU[li], self.pcd[li], self.pcev[li]
        bm = ((pids[:, None] >> torch.arange(m, device=dev)) & 1).float()
        Mm = torch.einsum("pb,bij->pij", bm, G) + torch.diag(1.0 / ev)
        Ut = U[tb:tb + HD] * d[tb:tb + HD, None]
        out = []
        with _Cusolver():
            for p0 in range(0, P, PC_PCHUNK):                                 # fixed chunks: same on both sides
                p1 = min(P, p0 + PC_PCHUNK)
                Lc = torch.linalg.cholesky(Mm[p0:p1])
                out.append((p0, p1, Lc, torch.linalg.solve_triangular(Lc, Ut.T.expand(p1 - p0, -1, -1), upper=False)))
        return out, Ut

    def _pat_var(self, li, tb, mats):
        """model residual variance of the 128 y comps per pattern [P, 128]: d^2 psi + diag(Ut M_p^-1 Ut^T)"""
        d, psi = self.pcd[li][tb:tb + HD], self.pcpsi[li][tb:tb + HD]
        return torch.cat([W1.pow(2).sum(1) for _, _, _, W1 in mats]) + (d * d * psi)[None]

    def _vat_shift(self, var, inv):
        """per (token, comp) table shift (1/NSUB octave) from the pattern variances: log2 ratio to the head's mean"""
        v = var[inv]                                                          # [n, 128]
        r = torch.log2(v / v.mean(0, keepdim=True).clamp_min(1e-30))
        return torch.round(VAT_A * 0.5 * NSUB * r).clamp(-VAT_MAX, VAT_MAX).long()

    def _pc_pred(self, li, tb, X, av, Db, Ubs, G, n, dev, pids, inv, P):
        """Sources stacked: X [m, n, 128] decoded y minus group mean, av [m, n] bool availability, per-block terms
        Db [m, 128], Ubs [m, 128, R], G [m, R, R] (from _pc_blk; zeros for heads without kept tokens); availability
        patterns pids [P] (bit j = source j) and row -> pattern index inv [n] (from _plan).
        -> prediction [n, 128] for the 128 y components at index tb.. of layer li's joint model, pattern variances
        [P, 128] (None when there are no sources)"""
        pred = torch.zeros(n, HD, device=dev)
        m = X.shape[0]
        if m == 0 or n == 0:
            return pred, None
        R = self.pcU.shape[-1]
        z = torch.empty(n, R, device=dev)
        for c in range(0, n, 4096):                                            # [m, rows, R] temporaries bounded
            z[c:c + 4096] = (torch.matmul(X[:, c:c + 4096] / Db[:, None], Ubs) * av[:, c:c + 4096, None]).sum(0)
        mats, Ut = self._pat_mats(li, tb, G, pids, P, m, dev)
        A = torch.empty(P, R, HD, device=dev)                                   # [P, R, 128] (pattern 0: z = 0)
        with _Cusolver():
            for p0, p1, Lc, W1 in mats:                                       # cholesky_solve loops per matrix
                A[p0:p1] = torch.linalg.solve_triangular(Lc.transpose(1, 2), W1, upper=True)
        var = self._pat_var(li, tb, mats) if PC_VAT else None
        del mats
        # rows x all patterns in one GEMM, then pick each row's pattern (gathering A per row was ~45% of the GPU
        # time: P <= ~100 patterns, so the extra flops are cheaper than the per-row 196 KB gather + gemv)
        Af = A.permute(1, 0, 2).reshape(R, P * HD)
        B = max(64, PC_PRED_ELEMS // (P * HD))
        for c in range(0, n, B):
            full = torch.matmul(z[c:c + B], Af).view(-1, P, HD)
            pred[c:c + B] = full.gather(1, inv[c:c + B, None, None].expand(-1, 1, HD))[:, 0]
        return pred, var

    def _pc_blk(self, li, base, nz):
        """per input block (index base, model noise nz [128]): d_b, U_b / D_b, U_b^T D_b^-1 U_b (computed once per block)"""
        U, d, psi = self.pcU[li][base:base + HD], self.pcd[li][base:base + HD], self.pcpsi[li][base:base + HD]
        Ubs = U / (psi + nz / (d * d))[:, None]
        return d, Ubs, U.T @ Ubs

    def _chain(self, li, w, mt, dk, pl, Y=None, bud=None, side=None, sym=None):
        """Code (encoder: Y [8, S, 128] true y, bud bits) or reconstruct (decoder: sym) the 8 heads of layer li, type w,
        in order. dk = K chain output (for w == 'v'). pl = _plan(li, mt). side: dict with m/c/d [36, 8, 128 | 8]
        (written by the encoder). No host syncs (shapes come from pl).
        Returns (Yd [8, S, 128], noise [8, 128], means [8, 128], syms (enc: [(int16 [n, 128], coded mask [128])] per
        head, full width; compacted per stream group) | used count (dec), None, blocks)
        blocks = (Db [8, 128], Ubs [8, 128, R], G [8, R, R]) per head (zeros for heads without kept tokens)."""
        E = self.ecsq
        dev = mt.device
        S = mt.shape[-1]
        R = self.pcU.shape[-1]
        tb = 0 if w == "k" else 1024
        Yd = torch.zeros(N_KV, S, HD, device=dev)
        noise = torch.zeros(N_KV, HD, device=dev)
        means = torch.zeros(N_KV, HD, device=dev)
        Db = self.pcd[li][tb:tb + N_KV * HD].view(N_KV, HD).clone()
        UB = torch.zeros(N_KV, HD, R, device=dev)
        GB = torch.zeros(N_KV, R, R, device=dev)
        syms, off = [], 0
        cross = PC_KX if w == "k" else PC_V in ("kx", "x")
        for h in range(N_KV):
            n = pl["n"][h]
            if n == 0:
                if Y is not None:
                    side["m"][li, h] = 0
                    side["c"][li, h] = -30000
                    side["d"][li, h] = 0
                continue
            t, pids, inv, P = pl[w][h]
            Xs, avs, Ds, Us, Gs = [], [], [], [], []
            if cross and h:
                Xs.append(Yd[:h, t] - means[:h, None])
                avs.append(mt[:h, t])
                Ds.append(Db[:h])
                Us.append(UB[:h])
                Gs.append(GB[:h])
            if w == "v" and PC_V in ("kx", "k"):
                a = slice(0, N_KV) if PC_V == "kx" else slice(h, h + 1)
                Xs.append(dk[0][a, t] - dk[2][a, None])
                avs.append(mt[a, t])
                Ds.append(dk[5][0][a])
                Us.append(dk[5][1][a])
                Gs.append(dk[5][2][a])
            var = None
            if Xs:
                pred, var = self._pc_pred(li, tb + h * HD, torch.cat(Xs), torch.cat(avs), torch.cat(Ds),
                                          torch.cat(Us), torch.cat(Gs), n, dev, pids, inv, P)
            else:
                pred = torch.zeros(n, HD, device=dev)
            if Y is not None:
                res = Y[h, t] - pred
                mean = res.mean(0).half()
                u = res - mean.float()
                cs = E.scale_code(u.pow(2).mean(0).sqrt())
                cd = E.alloc(cs[None], bud[h] if torch.is_tensor(bud) and bud.dim() else bud)[0]   # per-head budget
                side["m"][li, h] = mean
                side["c"][li, h] = cs.to(torch.int16)
                side["d"][li, h] = cd.to(torch.int16)
            else:
                mean = side["m"][li, h]
                cs = side["c"][li, h].long()
                cd = side["d"][li, h].long()
            k, cm, cdc = E.kk(cs, cd)
            step = torch.exp2(cdc.float() / E.nsub)                           # [128] (per comp with ES)
            if PC_VAT:                                                        # per (token, comp) tables
                if Y is None:
                    kc = self._vat_k[(li, w, h)].long()
                elif var is not None:
                    kc = (k[None] + self._vat_shift(var, inv)).clamp(0, E.NK - 1)
                else:
                    kc = k.clamp_min(0)[None].expand(n, -1)
            else:
                kc = k.clamp_min(0)[None].expand(n, -1)
            if Y is not None:                                                 # all 128 comps, uncoded ones masked out
                s_ = E.quantize(u / step, kc)
                syms.append((s_.to(torch.int16), cm, kc.to(torch.int16)))
                uh = torch.where(cm, E.dequant(s_, kc) * step, torch.zeros((), device=dev))
            else:
                nc = pl["nc"][w][h]
                uh = torch.zeros(n, HD, device=dev)
                if nc:
                    ci = torch.argsort((~cm).to(torch.int8), stable=True)[:nc]   # coded comps, ascending
                    s_ = sym[off:off + n * nc].long().view(n, nc)
                    off += n * nc
                    uh[:, ci] = E.dequant(s_, kc[:, ci]) * step[ci]
            yt = pred + mean.float() + uh
            Yd[h, t] = yt
            noise[h] = torch.where(cm, self.DK[k.clamp(0, E.NK - 1)] * step * step, torch.exp2(2.0 * cs.float() / E.nsub))
            means[h] = yt.mean(0)
            Db[h], UB[h], GB[h] = self._pc_blk(li, tb + h * HD, noise[h])
        return Yd, noise, means, (syms if Y is not None else off), None, (Db, UB, GB)

    @staticmethod
    def _compact(syms, j=0):
        """[(int16 [n, 128], coded mask [128], tables int16 [n, 128])] -> entry j (0 symbols, 2 tables) of the coded
        components in stream order (head, token, comp), one host sync"""
        if not syms:
            return None
        s = torch.cat([x[j].flatten() for x in syms])
        m = torch.cat([x[1][None].expand(x[0].shape[0], -1).flatten() for x in syms])
        return s[m]

    def _encode_kv(self, getK, getV, keep_tc, kbl, vbl):
        dev = keep_tc.device
        E = self.ecsq
        side = {w: {"m": torch.zeros(N_LAYERS, N_KV, HD, dtype=torch.float16, device=dev),
                    "c": torch.zeros(N_LAYERS, N_KV, HD, dtype=torch.int16, device=dev),
                    "d": torch.zeros(N_LAYERS, N_KV, dtype=torch.int16, device=dev),
                    "w": [], "n": []} for w in "kv"}                     # streams live in the K dict
        allsym = {"k": [], "v": []}
        for li in range(N_LAYERS):
            mt = keep_tc[li]
            pl = self._plan(li, mt)
            Yk = torch.matmul(getK(li) - self.mu["k"][li][:, None], self.F["k"][li].transpose(1, 2))
            dk = self._chain(li, "k", mt, None, pl, Y=Yk, bud=kbl[li], side=side["k"])
            del Yk
            Yv = torch.matmul(getV(li) - self.mu["v"][li][:, None], self.F["v"][li].transpose(1, 2))
            dv = self._chain(li, "v", mt, dk, pl, Y=Yv, bud=vbl[li], side=side["v"])
            del Yv
            for w, dd in (("k", dk), ("v", dv)):
                allsym[w] += dd[3]
            del dk, dv
            if (li + 1) % RANS_GROUP == 0 or li == N_LAYERS - 1:            # one stream for K + V of this layer group
                l0 = (li // RANS_GROUP) * RANS_GROUP
                parts = [p for p in (self._compact(allsym["k"]), self._compact(allsym["v"])) if p is not None]
                sym = torch.cat(parts) if parts else None
                del parts
                if PC_VAT:                                                    # tables chosen in the chains
                    kp = [p for p in (self._compact(allsym["k"], 2), self._compact(allsym["v"], 2)) if p is not None]
                    k = torch.cat(kp) if kp else torch.zeros(0, dtype=torch.int16, device=dev)
                    del kp
                else:
                    k = torch.cat([self._kseq(side[w]["c"], side[w]["d"], keep_tc, l0, li + 1) for w in "kv"])
                allsym = {"k": [], "v": []}
                if sym is not None and sym.numel():
                    assert k.numel() == sym.numel()
                    wd, nn = E.encode(sym, k)
                else:
                    wd = nn = torch.zeros(0, dtype=torch.int16, device=dev)
                del sym, k
                side["k"]["w"].append(wd)
                side["k"]["n"].append(nn)
        return [side["k"], side["v"]]

    def _blocks_side(self, li, w, side, pl):
        """per-head block terms (Db, Ubs, G) of chain w of layer li from the side info alone (as the chain computes
        them after each head: they depend only on the integer scale / step codes)"""
        E = self.ecsq
        dev = side["c"].device
        R = self.pcU.shape[-1]
        tb = 0 if w == "k" else 1024
        Db = self.pcd[li][tb:tb + N_KV * HD].view(N_KV, HD).clone()
        UB = torch.zeros(N_KV, HD, R, device=dev)
        GB = torch.zeros(N_KV, R, R, device=dev)
        for h in range(N_KV):
            if pl["n"][h] == 0:
                continue
            cs = side["c"][li, h].long()
            cd = side["d"][li, h].long()
            k, cm, cdc = E.kk(cs, cd)
            step = torch.exp2(cdc.float() / E.nsub)
            nz = torch.where(cm, self.DK[k.clamp(0, E.NK - 1)] * step * step, torch.exp2(2.0 * cs.float() / E.nsub))
            Db[h], UB[h], GB[h] = self._pc_blk(li, tb + h * HD, nz)
        return Db, UB, GB

    def _vat_prepass(self, ek, ev, keep_tc, l0, l1):
        """decoder, PC_VAT: per (layer, chain, head) table indices [n, 128] of layers l0..l1-1 before the rANS decode
        (same pattern solves as the encoder's chain) -> (K tables, V tables) in stream order"""
        E = self.ecsq
        self._vat_k, self._plc = {}, {}
        tabs = {"k": [], "v": []}
        for li in range(l0, l1):
            mt = keep_tc[li]
            pl = self._plan(li, mt, (ek, ev))
            self._plc[li] = pl
            blk = {w: self._blocks_side(li, w, sd, pl) for w, sd in (("k", ek), ("v", ev))}
            for w, sd in (("k", ek), ("v", ev)):
                tb = 0 if w == "k" else 1024
                cross = PC_KX if w == "k" else PC_V in ("kx", "x")
                for h in range(N_KV):
                    n = pl["n"][h]
                    if n == 0:
                        continue
                    t, pids, inv, P = pl[w][h]
                    k, cm, _ = E.kk(sd["c"][li, h].long(), sd["d"][li, h].long())
                    Ds, Us, Gs = [], [], []
                    if cross and h:
                        Ds.append(blk[w][0][:h]); Us.append(blk[w][1][:h]); Gs.append(blk[w][2][:h])
                    if w == "v" and PC_V in ("kx", "k"):
                        a = slice(0, N_KV) if PC_V == "kx" else slice(h, h + 1)
                        Ds.append(blk["k"][0][a]); Us.append(blk["k"][1][a]); Gs.append(blk["k"][2][a])
                    if Gs:
                        G = torch.cat(Gs)
                        mats, _ = self._pat_mats(li, tb + h * HD, G, pids, P, G.shape[0], mt.device)
                        kc = (k[None] + self._vat_shift(self._pat_var(li, tb + h * HD, mats), inv)).clamp(0, E.NK - 1)
                        del mats
                    else:
                        kc = k.clamp_min(0)[None].expand(n, -1)
                    kc = kc.to(torch.int16)
                    self._vat_k[(li, w, h)] = kc
                    tabs[w].append((kc, cm, kc))
        return self._compact(tabs["k"], 2), self._compact(tabs["v"], 2)

    def _decode_layer_kv(self, ek, ev, keep_tc, li, offk, offv):
        if li % RANS_GROUP == 0:                                             # first layer of a stream group
            ek["_sym"] = ev["_sym"] = None
            g = li // RANS_GROUP
            if PC_VAT:
                l0, l1 = g * RANS_GROUP, min(N_LAYERS, (g + 1) * RANS_GROUP)
                kk, kv_ = self._vat_prepass(ek, ev, keep_tc, l0, l1)
                kk = kk if kk is not None else torch.zeros(0, dtype=torch.int16, device=keep_tc.device)
                kv_ = kv_ if kv_ is not None else torch.zeros(0, dtype=torch.int16, device=keep_tc.device)
                nk = kk.numel()
                if nk + kv_.numel():
                    sy = self.ecsq.decode(ek["w"][g], ek["n"][g], torch.cat([kk, kv_]), nk + kv_.numel())
                    ek["_sym"], ev["_sym"] = sy[:nk], sy[nk:]
                else:
                    ek["_sym"], ev["_sym"] = kk, kv_
            else:
                ek["_sym"], ev["_sym"] = self._decode_stream(ek, ev, keep_tc, g)
            offk = offv = 0
        mt = keep_tc[li]
        pl = self._plc.pop(li) if PC_VAT and li in getattr(self, "_plc", {}) else self._plan(li, mt, (ek, ev))
        dk = self._chain(li, "k", mt, None, pl, side=ek, sym=ek["_sym"][offk:])
        dv = self._chain(li, "v", mt, dk, pl, side=ev, sym=ev["_sym"][offv:])
        Xk = torch.matmul(dk[0], self.G["k"][li].transpose(1, 2)) + self.mu["k"][li][:, None]
        Xv = torch.matmul(dv[0], self.G["v"][li].transpose(1, 2)) + self.mu["v"][li][:, None]
        return Xk, Xv, offk + dk[3], offv + dv[3]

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
        if REFIT_V:
            N_QCOMP = REFIT_NQ
        if AM:
            N_QCOMP = AM_NQ
        qpos = None
        try:
            feed = rep + ids[start:]
            if SCORER == "chunk":
                smax, Qc, qpos = self._score_chunks(kv, ids, start, S, N_QCOMP)
            elif SCORER == "union":
                smax, Qc = self._score(kv, feed, S)
                sch, _, _ = self._score_chunks(kv, ids, start, S, 1)
                smax = torch.maximum(_pct_rank(smax), _pct_rank(sch)) + 1e-6
                del sch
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
            ta = time.time()
            amst = self._am(kv, Qc, s >= top[ktot - 1], S, len(feed), nraw, extra, qpos)
            torch.cuda.synchronize()
            amst["t_am"] = round(time.time() - ta, 2)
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
            if HEAD_BITS:                                                     # per-head budgets, same total bits
                cnt = mt.sum(-1).float()                                      # [36, 8] coded vectors per head
                hm = (self.head_r / self.head_r.mean()).clamp_min(1e-6).pow(HB_POW).clamp(HB_MIN, HB_MAX)
                hm = hm * cnt.sum() / (hm * cnt).sum().clamp_min(1e-9)
                if "k" in HB_WHICH:
                    kbl = torch.tensor([float(x) for x in kbl], device=dev)[:, None] * hm
                if "v" in HB_WHICH:
                    vbl = torch.tensor([float(x) for x in vbl], device=dev)[:, None] * hm
            e_k, e_v = self._encode_kv(lambda li: kv[li][0][0].float() * cos - _rot_half(kv[li][0][0].float()) * sin,
                                       lambda li: kv[li][1][0].float(), mt, kbl, vbl)
            ek.append(e_k)
            ev.append(e_v)
            masks.append(_zpack(m))
        keep = prev
        out = {"S": S, "nraw": nraw, "masks": masks,
               "kr": torch.stack([kv[li][0][0, :, :nraw] for li in range(N_LAYERS)]),
               "vr": torch.stack([kv[li][1][0, :, :nraw] for li in range(N_LAYERS)]),
               "k": ek, "v": ev}
        torch.cuda.synchronize()
        self.last_stats = dict(kept_frac=round(float(keep.float().mean()), 4), nfit=nfit, **amst, sq_text=getattr(self, "_sq_text", ""), t_score=round(t1 - t0, 2),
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
            e.pop("_sym", None)
        cos, sin = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        cnt = keep.sum(-1)                                                   # [36, 8]
        cmax = cnt.max(-1).values.tolist()                                   # host values for all layers: one sync
        cfull = ((cnt.min(-1).values == cnt.max(-1).values) & (cnt.max(-1).values > 0)).tolist()   # == M.all()
        out = []
        for li in range(N_LAYERS):
            Kp = torch.zeros(N_KV, S, HD, device=dev)
            V = torch.zeros(N_KV, S, HD, device=dev)
            for ti, mt in enumerate(mts):
                xk, xv, offs[ti][0], offs[ti][1] = self._decode_layer_kv(c["k"][ti], c["v"][ti], mt, li,
                                                                          offs[ti][0], offs[ti][1])
                Kp = torch.where(mt[li][..., None], xk, Kp)
                V = torch.where(mt[li][..., None], xv, V)
                del xk, xv
            K = Kp * cos + _rot_half(Kp) * sin
            del Kp
            K[:, :nraw] = c["kr"][li].float()
            V[:, :nraw] = c["vr"][li].float()
            L = max(int(cmax[li]), 1)
            order = torch.argsort((~keep[li]).to(torch.int8), dim=-1, stable=True)[:, :L]   # kept positions first
            Kc = torch.gather(K, 1, order[..., None].expand(-1, -1, HD))
            Vc = torch.gather(V, 1, order[..., None].expand(-1, -1, HD))
            del K, V
            M = torch.arange(L, device=dev)[None, :] < cnt[li][:, None]
            Kc[~M] = 0
            Vc[~M] = 0
            if cfull[li]:
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16)))
            else:
                out.append((Kc[None].to(torch.bfloat16), Vc[None].to(torch.bfloat16), M[None]))
        return out

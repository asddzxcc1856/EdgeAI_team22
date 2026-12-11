"""KV cache compressor for the KV Cache Compression Hackathon (Qwen3-8B), standard version.

compress() never runs the model. It only uses the KV cache and the question-window queries it is
handed, so its behaviour does not depend on how the evaluator decodes the first answer token.

  1. Scoring (SnapKV): attention of the last `query_window` prompt queries (the question and the
     chat-template tail) over all prompt keys, causal inside the window, fp32 softmax; mean over the
     window, max over the query heads that share a KV head (GQA), max-pooled along tokens.
  2. Kept tokens: the first `n_sink` tokens (attention sinks, StreamingLLM), the last `recent` tokens
     (question + template), and `keep` of the remaining tokens, chosen per layer with a head-adaptive
     budget (Ada-KV: every head first gets `alpha` of an even share, the rest of the layer budget goes
     to the highest scores among all heads of that layer).
  3. Quantization: keys moved back to pre-RoPE space, per-head mean (assets.pt) subtracted,
     randomized Hadamard rotation, Lloyd-Max Gaussian codebook with one least-squares fp16 scale per
     vector. Sinks at 8 bits; recent window at its own K:V bits; kept middle tokens in two tiers by
     score (mixed precision as in MiKV / ZipCache): the top `hi` share at `hbits`, the rest at `mbits`.
     Exact strings (UUIDs, numbers) are copied from the high tier, which 2 bits could not do reliably.
  4. Serialization: one uint8 tensor (header, per-head counts and delta-coded positions per tier,
     packed codes); LZMA2 over the body.

decompress() only unpacks bytes with tensor math and rebuilds [1, Hkv, L, D] per layer, with a mask
when the heads of a layer keep different numbers of tokens. New tokens continue at the original
position numbering (as the rules specify), so kept keys carry their original RoPE positions.
"""

import lzma
import math
import os
import struct

import torch
import torch.nn.functional as F

_MAGIC = b"KVS2"
# magic, flags, L, Hkv, D/8, n_sink, sink bits, recent K:V bits, high-tier K:V bits, low-tier K:V bits,
# recent count, seq_len, rope theta
_HDR = "<4sBBBBBBBBBBBBHIf"
_F_LZMA, _F_FAST, _F_PREROPE, _F_MEAN, _F_TC, _F_RTC, _F_TCROT = 1, 2, 4, 8, 16, 32, 64
# With _F_TC the low-tier K:V header fields hold the average bits per coordinate in eighths;
# with _F_RTC the recent-window K:V fields do (recent window transform-coded too).
_LZ = {6: [{"id": lzma.FILTER_LZMA2, "preset": 6}], 1: [{"id": lzma.FILTER_LZMA2, "preset": 1}]}

# Lloyd-Max reconstruction levels for a unit Gaussian (Max, 1960).
_LLOYD_MAX = {
    1: [-0.7979, 0.7979],
    2: [-1.5104, -0.4528, 0.4528, 1.5104],
    3: [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
    4: [-2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326],
}


def _env(name, default):
    return os.environ.get(name, default)


def _bits(s):
    k, v = s.split(":")
    return int(k), int(v)


def _rotation(d):
    """Deterministic randomized Hadamard matrix (orthonormal); identity if d is not a power of 2."""
    if d & (d - 1):
        return torch.eye(d, dtype=torch.float64)
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / math.sqrt(d)
    s, signs = 0x2545F491, []
    for _ in range(d):
        s = (1103515245 * s + 12345) & 0x7FFFFFFF
        signs.append(1.0 if (s >> 16) & 1 else -1.0)
    return torch.tensor(signs, dtype=torch.float64)[:, None] * h


def _pack(codes, bits):
    """Pack uint8 codes (< 2**bits) into bytes, LSB first."""
    if bits == 8:
        return codes
    dev = codes.device
    if 8 % bits == 0:
        per = 8 // bits
        pad = (-codes.numel()) % per
        c = torch.cat([codes, codes.new_zeros(pad)]).view(-1, per).to(torch.int32)
        sh = torch.arange(per, device=dev, dtype=torch.int32) * bits
        return (c << sh).sum(1).to(torch.uint8)
    b = (codes.to(torch.int32).unsqueeze(1) >> torch.arange(bits, device=dev, dtype=torch.int32)) & 1
    b = b.flatten()
    b = torch.cat([b, b.new_zeros((-b.numel()) % 8)]).view(-1, 8)
    return (b << torch.arange(8, device=dev, dtype=torch.int32)).sum(1).to(torch.uint8)


def _unpack(buf, bits, n):
    if bits == 8:
        return buf[:n]
    dev = buf.device
    if 8 % bits == 0:
        per = 8 // bits
        sh = torch.arange(per, device=dev, dtype=torch.int32) * bits
        c = (buf.to(torch.int32).unsqueeze(1) >> sh) & ((1 << bits) - 1)
        return c.flatten()[:n].to(torch.uint8)
    b = (buf.to(torch.int32).unsqueeze(1) >> torch.arange(8, device=dev, dtype=torch.int32)) & 1
    b = b.flatten()[: n * bits].view(n, bits)
    return (b << torch.arange(bits, device=dev, dtype=torch.int32)).sum(1).to(torch.uint8)


def _packed_len(n, bits):
    return n if bits == 8 else (n * bits + 7) // 8


def _lloyd_max(b, iters=200):
    """b-bit Lloyd-Max quantizer for N(0, 1): (levels, mean squared error). Deterministic."""
    n = 1 << b
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    lv = [-3 + 6 * (i + 0.5) / n for i in range(n)]
    for _ in range(iters):
        th = [-math.inf] + [(lv[i] + lv[i + 1]) / 2 for i in range(n - 1)] + [math.inf]
        new = []
        for i in range(n):
            lo, hi = th[i], th[i + 1]
            num = (0.0 if lo == -math.inf else phi(lo)) - (0.0 if hi == math.inf else phi(hi))
            den = (1.0 if hi == math.inf else cdf(hi)) - (0.0 if lo == -math.inf else cdf(lo))
            new.append(num / max(den, 1e-300))
        lv = new
    xs = torch.linspace(-9, 9, 180001, dtype=torch.float64)
    pdf = torch.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi)
    t = torch.tensor(lv, dtype=torch.float64)
    q = t[torch.bucketize(xs, (t[1:] + t[:-1]) / 2)]
    return lv, float(((xs - q) ** 2 * pdf).sum() * (xs[1] - xs[0]))


def _allocate(lam, total, eps, max_bits=8):
    """Integer bits per coordinate minimising sum lam_i * eps[b_i] with sum b_i = total (greedy, exact for
    convex eps). lam: list of variances. Returns a list of bits."""
    import heapq
    b = [0] * len(lam)
    heap = [(-lam[i] * (eps[0] - eps[1]), i) for i in range(len(lam))]
    heapq.heapify(heap)
    for _ in range(total):
        _, i = heapq.heappop(heap)
        b[i] += 1
        if b[i] < max_bits:
            heapq.heappush(heap, (-lam[i] * (eps[b[i]] - eps[b[i] + 1]), i))
    return b


class KVCompressor:
    query_window = 128

    def __init__(self, model, tokenizer):
        self.dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        cfg = getattr(model, "config", None)
        theta = getattr(cfg, "rope_theta", None)
        if theta is None:
            theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
        self.theta = float(theta or 1e6)  # Qwen3 default when no config is available
        scaling = (getattr(cfg, "rope_scaling", None) or {}) if cfg is not None else {}
        self.rope_plain = scaling.get("rope_type", scaling.get("type", "default")) == "default"
        self.hidden = int(getattr(cfg, "hidden_size", -1) or -1) if cfg is not None else -1

        # Offline per-(layer, KV head) means of pre-RoPE keys and of values (generic calibration text).
        self.mu_k = self.mu_v = None
        self.tcF = None  # transform coding: {"K": (F, F^-1, lambda), "V": ...}, each [L, Hkv, ...]
        path = _env("KVS_ASSETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"))
        if os.path.exists(path):
            a = torch.load(path, map_location="cpu", weights_only=True)
            hs = int(a.get("hidden_size", -1))
            if self.hidden < 0 or hs < 0 or hs == self.hidden:
                self.mu_k = a["mu_k"].float().to(self.dev)  # [L, Hkv, D]
                self.mu_v = a["mu_v"].float().to(self.dev)
                if "tc_Fk" in a:
                    self.tcF = {}
                    for kind in ("k", "v"):
                        Fm = a[f"tc_F{kind}"].double()
                        self.tcF[kind.upper()] = (Fm.float().to(self.dev), torch.linalg.inv(Fm).float().to(self.dev),
                                                  a[f"tc_l{kind}"].double().clamp_min(0))
        self.tc_lv, self.tc_th, self.tc_eps = {}, {}, [1.0]
        if self.tcF is not None:
            for b in range(1, 9):
                lv, mse = _lloyd_max(b)
                self.tc_lv[b] = torch.tensor(lv, dtype=torch.float32, device=self.dev)
                self.tc_th[b] = (self.tc_lv[b][1:] + self.tc_lv[b][:-1]) / 2
                self.tc_eps.append(mse)
        self._alloc = {}

        self.rots = {}
        self.levels = {b: torch.tensor(v, dtype=torch.float32, device=self.dev) for b, v in _LLOYD_MAX.items()}
        self.thr = {b: (v[1:] + v[:-1]) / 2 for b, v in self.levels.items()}

        # Settings (environment overrides exist only for local experiments).
        # Defaults chosen on Qwen3-4B dev with a teacher-forced proxy (NLL increase of the uncompressed answer):
        # key precision matters far more than value precision (keep 30%: 4:2 -> 0.053, 2:4 -> 0.191), so
        # keep 25% at 3:2 (0.089) beats keep 30% at 2:2 (0.231) at the same size (~22x before LZMA).
        self.keep = float(_env("KVS_KEEP", "0.15"))      # share of the middle tokens kept
        self.recent = int(_env("KVS_RECENT", "128"))     # last tokens always kept
        self.n_sink = int(_env("KVS_SINK", "4"))         # first tokens always kept, 8-bit
        self.sink_bits = 8
        self.rbits = _bits(_env("KVS_RBITS", "4:4"))     # recent window K:V bits
        self.mbits = _bits(_env("KVS_BITS", "3:2"))      # selected middle tokens K:V bits
        self.hi = float(_env("KVS_HI", "0.0"))           # share of the kept middle tokens stored at hbits
        self.hbits = _bits(_env("KVS_HBITS", "4:4"))     # high tier K:V bits (highest-scoring kept tokens)
        # Every head keeps the same number of tokens, so decompress() returns plain (k, v) of one length L
        # for all layers and heads, with no mask. Head-adaptive budgets (Ada-KV, `alpha` floor) need a
        # per-head mask; that form scored 33 on the official leaderboard against 97+ locally, so it is off.
        self.uniform = _env("KVS_UNIFORM", "1") == "1"
        self.alpha = float(_env("KVS_ALPHA", "0.2"))     # Ada-KV per-head floor (only if not uniform)
        # Spreading: a token's score is the max score within `before` tokens after it and `after` tokens before
        # it, so a high-scoring token pulls in its neighbours and whole spans (UUIDs, multi-value needles) stay.
        # Symmetric 15/15 (max-pool 31) still lost the tail of a UUID that follows the matched key phrase.
        self.after = int(_env("KVS_AFTER", "15"))        # tokens kept after a high-scoring token
        self.before = int(_env("KVS_BEFORE", "15"))      # tokens kept before a high-scoring token
        # Longer, weaker reach forward: tokens up to `tail` after a token get `tail_w` of its score, so only
        # strong matches (the key the question asks about) pull in a long answer that follows them.
        # tail 48 at weight 0.3 fixed a UUID whose second half was dropped and had the lowest mean dNLL over
        # dev + heldout (0.0855 against 0.0910 without it).
        self.tail = int(_env("KVS_TAIL", "48"))
        self.tail_w = float(_env("KVS_TAIL_W", "0.3"))
        self.use_lzma = _env("KVS_LZMA", "1") == "1"
        # Transform coding of the kept middle tokens (needs tc_* in assets.pt): average bits per coordinate
        # for K and V, in eighths. Replaces `mbits` for those tokens; V bits 0 = values stay in the Hadamard
        # codec at mbits[1]. 4B dev, teacher-forced (keep 0.25): K TC 1.5 + V Hadamard 2, recent K TC 3 gives
        # dNLL 0.094 at CR 30.4 (no LZMA) against 0.095 at 22.1 for Hadamard 3:2. TC values were much worse.
        # Without tc_* in assets.pt (or for another model) everything falls back to the Hadamard codec.
        tcb = _env("KVS_TCBITS", "1.5:0")
        self.tc_bits = tuple(int(round(float(x) * 8)) for x in tcb.split(":")) if tcb and self.tcF else None
        # Same for the recent window (only together with tc_bits).
        rtb = _env("KVS_RTCBITS", "3:0")
        self.rtc_bits = tuple(int(round(float(x) * 8)) for x in rtb.split(":")) if rtb and self.tcF else None
        # PCA coordinates are heavy-tailed, and the tokens that matter (needles) are often the outliers that a
        # Gaussian Lloyd-Max quantizer clips. A random rotation inside each equal-bits group of (unit-variance)
        # coordinates spreads an outlier over the group, as the Hadamard codec does over the whole vector.
        # Measured: no gain for keys (dNLL 0.0064 against 0.0058 without, 4B needles), so off.
        self.tc_rot = _env("KVS_TCROT", "0") == "1"
        self._grots = {}

    # ------------------------------------------------------------------ transform coding
    def _groups(self, lam16, avg8):
        """Bit allocation from the stored per-coordinate variances: [(bits, column index tensor)]."""
        lam = lam16.float().cpu().tolist()
        b = torch.tensor(_allocate(lam, (avg8 * len(lam)) // 8, self.tc_eps))
        return [(bb, (b == bb).nonzero().flatten().to(self.dev)) for bb in range(1, 9) if bool((b == bb).any())]

    def _grot(self, n):
        """Fixed random orthogonal n x n matrix (seeded CPU generator + float64 QR: the same in both processes)."""
        if n not in self._grots:
            g = torch.Generator().manual_seed(7919 + n)
            Q, Rm = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
            self._grots[n] = (Q * torch.sign(torch.diagonal(Rm))[None, :]).float().to(self.dev)
        return self._grots[n]

    def _tc_encode(self, x, kind, l, h, avg8, parts, rot=False):
        """x [n, D] (mean removed, pre-RoPE for keys) -> parts: per-coordinate variances (fp16), per-vector
        scales (fp16), codes per bit width. The basis comes from calibration; the variances, and so the bit
        allocation, are measured on this sample, so a sample unlike the calibration text is still coded well."""
        y = x @ self.tcF[kind][0][l, h]
        # bf16, not fp16: metric-whitened key variances reach 1e8 and overflow fp16 (inf -> NaN on decode)
        lam16 = y.pow(2).mean(0).clamp_min(1e-12).to(torch.bfloat16)
        sd = lam16.float().sqrt()
        s = (y.pow(2).sum(1) / sd.pow(2).sum()).sqrt().clamp_min(1e-12)
        z = y / (s[:, None] * sd)
        q = torch.zeros_like(y)
        codes = []
        for bb, cols in self._groups(lam16, avg8):
            Q = self._grot(cols.numel()) if rot and cols.numel() > 1 else None
            zg = z[:, cols] @ Q if Q is not None else z[:, cols].contiguous()
            c = torch.bucketize(zg, self.tc_th[bb])
            qg = self.tc_lv[bb][c]
            q[:, cols] = qg @ Q.T if Q is not None else qg
            codes.append((c, bb))
        q = q * sd
        s = ((y * q).sum(1) / q.pow(2).sum(1).clamp_min(1e-12)).clamp_min(1e-8)  # least-squares scale
        parts.append(lam16.view(torch.uint8))
        if avg8 >= 24:  # >= 3 bits: fp16 scales (the 8-bit code below would dominate the error)
            parts.append(s.half().view(torch.uint8))
        else:  # 8-bit log2 codes, step 1/32 octave (<= 1.1%, far below the ~9% coding error at 1-2 bits),
            # anchored at the segment's largest scale (8 octaves of range; tinier vectors are clamped up)
            ls = s.log2()
            lo = (torch.ceil(ls.max() * 32) / 32 - 255 / 32).half()
            parts.append(lo.view(1).view(torch.uint8))
            parts.append(((ls - lo.float()) * 32).round().clamp(0, 255).to(torch.uint8))
        for c, bb in codes:
            parts.append(_pack(c.to(torch.uint8).flatten(), bb))

    def _tc_decode(self, take, n, kind, l, h, avg8, D, rot=False):
        lam16 = take(2 * D).clone().view(torch.bfloat16)
        if avg8 >= 24:
            s = take(2 * n).clone().view(torch.float16).float()
        else:
            lo = take(2).clone().view(torch.float16).float()
            s = torch.exp2(lo + take(n).float() / 32)
        q = torch.zeros(n, D, device=self.dev)
        for bb, cols in self._groups(lam16, avg8):
            m = n * cols.numel()
            c = _unpack(take(_packed_len(m, bb)), bb, m).view(n, cols.numel())
            qg = self.tc_lv[bb][c.long()]
            q[:, cols] = qg @ self._grot(cols.numel()).T if rot and cols.numel() > 1 else qg
        return (q * lam16.float().sqrt() * s[:, None]) @ self.tcF[kind][1][l, h]

    # ------------------------------------------------------------------ helpers
    def _rot(self, D):
        if D not in self.rots:
            self.rots[D] = _rotation(D).float().to(self.dev)
        return self.rots[D]

    def _inv_freq(self, D):
        ar = torch.arange(0, D, 2, dtype=torch.int64, device=self.dev).float() / D
        return 1.0 / (self.theta ** ar)

    def _rope_at(self, x, pos, inv_freq, inverse=False):
        """Rotary embedding (HF rotate_half convention) of rows x [n, D] at positions pos [n]."""
        f = pos.float()[:, None] * inv_freq[None]
        emb = torch.cat([f, f], dim=-1)
        h = x.shape[1] // 2
        rot = torch.cat([-x[:, h:], x[:, :h]], dim=-1)
        return x * emb.cos() - rot * emb.sin() if inverse else x * emb.cos() + rot * emb.sin()

    def _quant(self, y, bits):
        """y: [N, D] rotated fp32 -> (codes uint8 [N, D], scales fp16 [N])."""
        if bits == 8:
            s = (y.abs().amax(1) / 127.0).clamp_min(1e-8)
            c = (torch.round(y / s[:, None]).clamp(-127, 127) + 128).to(torch.uint8)
            return c, s.half()
        lv, th = self.levels[bits], self.thr[bits]
        s = (y.norm(dim=1) / math.sqrt(y.shape[1])).clamp_min(1e-8)
        c = torch.bucketize((y / s[:, None]).contiguous(), th)
        qv = lv[c]
        s = ((y * qv).sum(1) / (qv * qv).sum(1).clamp_min(1e-12)).clamp_min(1e-8)  # least-squares scale
        return c.to(torch.uint8), s.half()

    def _dequant(self, c, s, bits, D):
        y = (c.float() - 128.0) * s.float()[:, None] if bits == 8 else self.levels[bits][c.long()] * s.float()[:, None]
        return y @ self._rot(D).T

    def _scores(self, K, q, S):
        """K [Hkv, S, D] post-RoPE keys, q [Hq, W, D] post-RoPE window queries -> [Hkv, S] importance."""
        Hkv, D = K.shape[0], K.shape[2]
        Hq, W = q.shape[0], q.shape[1]
        G = Hq // Hkv
        lg = torch.matmul(q.reshape(Hkv, G * W, D).float(), K.float().transpose(1, 2)) * D ** -0.5
        lg = lg.view(Hkv, G, W, S)
        # causal mask inside the window: window query i sits at position S - W + i
        qi = torch.arange(W, device=K.device)[:, None] + (S - W)
        kj = torch.arange(S, device=K.device)[None, :]
        lg = lg.masked_fill((kj > qi)[None, None], float("-inf"))
        p = torch.softmax(lg, dim=-1).mean(2).amax(1)  # mean over window, max over GQA group
        return self._spread(p)

    def _spread(self, p):
        """p [H, S] >= 0 -> max(p over [t - after, t + before], tail_w * p over [t - tail, t])."""
        def pool(x, a, b):  # out[t] = max(x[t - a .. t + b]); zero padding is neutral for x >= 0
            return F.max_pool1d(F.pad(x[:, None], (a, b)), a + b + 1, stride=1)[:, 0] if a + b > 0 else x
        out = pool(p, self.after, self.before)
        if self.tail > self.after and self.tail_w > 0:
            out = torch.maximum(out, self.tail_w * pool(p, self.tail, 0))
        return out

    def _select(self, s, budget):
        """Head-adaptive top-`budget` of s [Hkv, M] -> bool mask [Hkv, M]."""
        Hkv, M = s.shape
        sel = torch.zeros(Hkv, M, dtype=torch.bool, device=s.device)
        budget = min(budget, Hkv * M)
        if budget <= 0:
            return sel
        if self.uniform:  # the same count in every head: no padding, no mask
            k = budget // Hkv
            if k > 0:
                sel.scatter_(1, s.topk(k, dim=1).indices, True)
            return sel
        floor = min(M, int(self.alpha * budget / Hkv))
        if floor > 0:
            sel.scatter_(1, s.topk(floor, dim=1).indices, True)
        rest = budget - int(sel.sum())
        if rest > 0:
            idx = s.masked_fill(sel, float("-inf")).flatten().topk(rest).indices
            sel.view(-1)[idx] = True
        return sel

    def _section(self, y, bits, parts):
        c, s = self._quant(y @ self._rot(y.shape[1]), bits)
        parts.append(s.view(torch.uint8))
        parts.append(_pack(c.flatten(), bits))

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def compress(self, kv, queries, info):
        L = len(kv)
        _, Hkv, S, D = kv[0][0].shape
        dev = self.dev
        ns = min(self.n_sink, S)
        R = min(self.recent, S - ns)
        M = S - ns - R  # candidate (middle) tokens: positions ns .. S-R-1
        budget = int(round(self.keep * M * Hkv))
        use_mean = (self.mu_k is not None and tuple(self.mu_k.shape) == (L, Hkv, D))
        pre_rope = self.rope_plain
        inv_freq = self._inv_freq(D)
        flags = (_F_PREROPE if pre_rope else 0) | (_F_MEAN if use_mean else 0)

        sinkK, sinkV, recK, recV = [], [], [], []
        # two tiers of kept middle tokens: 0 = highest scores (hbits), 1 = the rest (mbits)
        tK, tV, tcounts, tposd = [[], []], [[], []], [[], []], [[], []]
        ar = torch.arange(S, device=dev)
        for li in range(L):
            K = kv[li][0][0].to(dev)  # [Hkv, S, D]
            V = kv[li][1][0].to(dev)
            hi = torch.zeros(Hkv, max(M, 0), dtype=torch.bool, device=dev)
            lo = hi.clone()
            if M > 0 and budget > 0:
                q = queries[li][0].to(dev) if queries is not None else None
                if q is None or q.shape[1] == 0:
                    s = V.float().norm(dim=-1)[:, ns:ns + M]  # no queries: fall back to value norms
                else:
                    s = self._scores(K, q, S)[:, ns:ns + M]
                sel = self._select(s, budget)
                n_hi = min(int(round(self.hi * int(sel.sum()))), int(sel.sum()))
                if n_hi > 0:
                    hi.view(-1)[s.masked_fill(~sel, float("-inf")).flatten().topk(n_hi).indices] = True
                lo = sel & ~hi
            mu_k = self.mu_k[li] if use_mean else None
            mu_v = self.mu_v[li] if use_mean else None
            for ti, mask in enumerate((hi, lo)):
                h, t = mask.nonzero(as_tuple=True)  # row-major: by head, then position
                pos = t + ns
                tcounts[ti].append(torch.bincount(h, minlength=Hkv))
                d = pos.clone()
                if d.numel() > 1:
                    d[1:] = torch.where(h[1:] == h[:-1], pos[1:] - pos[:-1], pos[1:])
                tposd[ti].append(d)
                mk, mv = K[h, pos].float(), V[h, pos].float()
                if pre_rope:
                    mk = self._rope_at(mk, pos, inv_freq, inverse=True)
                if use_mean:
                    mk, mv = mk - mu_k[h], mv - mu_v[h]
                tK[ti].append(mk)
                tV[ti].append(mv)
            sk = K[:, :ns].float().reshape(-1, D)
            sv = V[:, :ns].float().reshape(-1, D)
            rk = K[:, S - R:].float().reshape(-1, D)
            rv = V[:, S - R:].float().reshape(-1, D)
            if pre_rope:
                sk = self._rope_at(sk, ar[:ns].repeat(Hkv), inv_freq, inverse=True)
                rk = self._rope_at(rk, ar[S - R:].repeat(Hkv), inv_freq, inverse=True)
            if use_mean:
                sk, sv = sk - mu_k.repeat_interleave(ns, 0), sv - mu_v.repeat_interleave(ns, 0)
                rk, rv = rk - mu_k.repeat_interleave(R, 0), rv - mu_v.repeat_interleave(R, 0)
            sinkK.append(sk); sinkV.append(sv); recK.append(rk); recV.append(rv)

        use_tc = self.tc_bits is not None and use_mean and pre_rope
        use_rtc = use_tc and self.rtc_bits is not None and R > 0
        parts = [torch.cat(c).to(torch.int16).view(torch.uint8) for c in tcounts]
        parts += [torch.cat(d).to(torch.int32).to(torch.int16).view(torch.uint8) for d in tposd]
        # A transform-coded tier with V bits 0 codes only K that way; its V uses the Hadamard codec, and the
        # header's V field holds 128 + those bits (TC values are much worse than Hadamard at 2 bits: dNLL 0.036
        # against 0.009 on 4B needles, while TC keys match Hadamard keys at 3 bits and allow fewer bits).
        tc_vhad = use_tc and self.tc_bits[1] == 0
        rtc_vhad = use_rtc and self.rtc_bits[1] == 0
        sections = [(sinkK, self.sink_bits), (sinkV, self.sink_bits)]
        if not use_rtc:
            sections += [(recK, self.rbits[0]), (recV, self.rbits[1])]
        elif rtc_vhad:
            sections += [(recV, self.rbits[1])]
        sections += [(tK[0], self.hbits[0]), (tV[0], self.hbits[1])]
        if not use_tc:
            sections += [(tK[1], self.mbits[0]), (tV[1], self.mbits[1])]
        elif tc_vhad:
            sections += [(tV[1], self.mbits[1])]
        for ys, b in sections:
            y = torch.cat(ys)
            if y.shape[0]:
                self._section(y, b, parts)
        lo_bits = self.mbits
        rot = use_tc and self.tc_rot
        if rot:
            flags |= _F_TCROT
        if use_tc:  # low tier: transform coding per (layer, head), K then V
            flags |= _F_TC
            lo_bits = (self.tc_bits[0], 128 + self.mbits[1]) if tc_vhad else self.tc_bits
            for li in range(L):
                cnt = tcounts[1][li].tolist()
                ks, vs = torch.split(tK[1][li], cnt), torch.split(tV[1][li], cnt)
                for h in range(Hkv):
                    if cnt[h]:
                        self._tc_encode(ks[h], "K", li, h, lo_bits[0], parts, rot)
                        if not tc_vhad:
                            self._tc_encode(vs[h], "V", li, h, lo_bits[1], parts, rot)
        r_bits = self.rbits
        if use_rtc:  # recent window: transform coding per (layer, head), K then V
            flags |= _F_RTC
            r_bits = (self.rtc_bits[0], 128 + self.rbits[1]) if rtc_vhad else self.rtc_bits
            for li in range(L):
                rk_, rv_ = recK[li].view(Hkv, R, D), recV[li].view(Hkv, R, D)
                for h in range(Hkv):
                    self._tc_encode(rk_[h], "K", li, h, r_bits[0], parts, rot)
                    if not rtc_vhad:
                        self._tc_encode(rv_[h], "V", li, h, r_bits[1], parts, rot)
        body = torch.cat(parts).cpu().numpy().tobytes()
        if self.use_lzma and len(body) < 400 * 2 ** 20:
            fast = len(body) > 8 * 2 ** 20
            z = lzma.compress(body, format=lzma.FORMAT_RAW, filters=_LZ[1 if fast else 6])
            if len(z) < len(body):
                body, flags = z, flags | _F_LZMA | (_F_FAST if fast else 0)
        head = struct.pack(_HDR, _MAGIC, flags, L, Hkv, D // 8, ns, self.sink_bits, *r_bits, *self.hbits,
                           *lo_bits, R, S, self.theta)
        # A uint8 tensor is stored raw by torch.save (a bytes object would be re-encoded, ~1.5x larger).
        return torch.frombuffer(bytearray(head + body), dtype=torch.uint8)

    @torch.no_grad()
    def decompress(self, compressed):
        data = compressed.cpu().numpy().tobytes() if isinstance(compressed, torch.Tensor) else bytes(compressed)
        hl = struct.calcsize(_HDR)
        magic, flags, L, Hkv, d8, ns, sb, rkb, rvb, hkb, hvb, mkb, mvb, R, S, theta = struct.unpack(_HDR, data[:hl])
        assert magic == _MAGIC
        D, dev = d8 * 8, self.dev
        body = data[hl:]
        if flags & _F_LZMA:
            body = lzma.decompress(body, format=lzma.FORMAT_RAW, filters=_LZ[1 if flags & _F_FAST else 6])
        buf = torch.frombuffer(bytearray(body), dtype=torch.uint8).to(dev)
        off = 0

        def take(nbytes):
            nonlocal off
            t = buf[off:off + nbytes]
            off += nbytes
            return t

        def section(n, b):
            if n == 0:
                return torch.zeros(0, D, device=dev)
            s = take(2 * n).clone().view(torch.float16)
            c = _unpack(take(_packed_len(n * D, b)), b, n * D).view(n, D)
            return self._dequant(c, s, b, D)

        segs = torch.arange(L * Hkv, device=dev)
        tcounts = [take(2 * L * Hkv).clone().view(torch.int16).long() for _ in range(2)]  # (layer, head) order
        tseg, tpos = [], []
        for c in tcounts:
            n = int(c.sum())
            d = take(2 * n).clone().view(torch.int16).long() & 0xFFFF
            seg = torch.repeat_interleave(segs, c)
            if n:  # undo per-head delta coding: the first entry of each head is absolute
                cs = torch.cumsum(d, 0)
                first = (torch.cumsum(c, 0) - c).clamp(max=n - 1)
                d = cs - (cs - d)[first][seg]
            tseg.append(seg)
            tpos.append(d)
        sk, sv = section(L * Hkv * ns, sb), section(L * Hkv * ns, sb)
        rot = bool(flags & _F_TCROT)
        if flags & (_F_TC | _F_RTC):
            assert self.tcF is not None and tuple(self.tcF["K"][0].shape[:2]) == (L, Hkv), "assets.pt does not match"
        rtc_vhad = bool(flags & _F_RTC) and rvb >= 128  # recent V in the Hadamard codec, K transform-coded
        tc_vhad = bool(flags & _F_TC) and mvb >= 128
        if not flags & _F_RTC:
            rk, rv = section(L * Hkv * R, rkb), section(L * Hkv * R, rvb)
        elif rtc_vhad:
            rv = section(L * Hkv * R, rvb - 128)
        tk, tv = [section(int(tcounts[0].sum()), hkb)], [section(int(tcounts[0].sum()), hvb)]
        if flags & _F_TC:  # low tier: transform coding per (layer, head), K then V
            if tc_vhad:
                tv.append(section(int(tcounts[1].sum()), mvb - 128))
            ks, vs = [], []
            for i, n in enumerate(tcounts[1].tolist()):
                if n:
                    ks.append(self._tc_decode(take, n, "K", i // Hkv, i % Hkv, mkb, D, rot))
                    if not tc_vhad:
                        vs.append(self._tc_decode(take, n, "V", i // Hkv, i % Hkv, mvb, D, rot))
            tk.append(torch.cat(ks) if ks else torch.zeros(0, D, device=dev))
            if not tc_vhad:
                tv.append(torch.cat(vs) if vs else torch.zeros(0, D, device=dev))
        else:
            tk.append(section(int(tcounts[1].sum()), mkb))
            tv.append(section(int(tcounts[1].sum()), mvb))
        if flags & _F_RTC:  # recent window: transform coding per (layer, head), K then V
            ks, vs = [], []
            for i in range(L * Hkv):
                ks.append(self._tc_decode(take, R, "K", i // Hkv, i % Hkv, rkb, D, rot))
                if not rtc_vhad:
                    vs.append(self._tc_decode(take, R, "V", i // Hkv, i % Hkv, rvb, D, rot))
            rk = torch.cat(ks)
            if not rtc_vhad:
                rv = torch.cat(vs)
        seg, pos, mk, mv = torch.cat(tseg), torch.cat(tpos), torch.cat(tk), torch.cat(tv)

        if flags & _F_MEAN:
            assert self.mu_k is not None and tuple(self.mu_k.shape) == (L, Hkv, D), "assets.pt does not match"
            mk_ = self.mu_k.reshape(L * Hkv, D)
            mv_ = self.mu_v.reshape(L * Hkv, D)
            lh_s = segs.repeat_interleave(ns)
            lh_r = segs.repeat_interleave(R)
            sk, sv = sk + mk_[lh_s], sv + mv_[lh_s]
            rk, rv = rk + mk_[lh_r], rv + mv_[lh_r]
            mk, mv = mk + mk_[seg], mv + mv_[seg]
        if flags & _F_PREROPE:
            inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.int64, device=dev).float() / D))
            ar = torch.arange(S, device=dev)
            sk = self._rope_at(sk, ar[:ns].repeat(L * Hkv), inv)
            rk = self._rope_at(rk, ar[S - R:].repeat(L * Hkv), inv)
            mk = self._rope_at(mk, pos, inv)

        # Group both tiers by (layer, head) and put each head's tokens in original order:
        # sinks, kept middle tokens by position, then the recent window (attention does not depend on the
        # order because keys carry their RoPE, but chronological order is the least surprising layout).
        order = torch.sort(seg * (S + 1) + pos).indices
        seg, mk, mv = seg[order], mk[order], mv[order]
        counts = tcounts[0] + tcounts[1]

        bf = torch.bfloat16
        sk, sv = sk.to(bf).view(L, Hkv, ns, D), sv.to(bf).view(L, Hkv, ns, D)
        rk, rv = rk.to(bf).view(L, Hkv, R, D), rv.to(bf).view(L, Hkv, R, D)
        mk, mv = mk.to(bf), mv.to(bf)
        cnt = counts.view(L, Hkv)
        first_all = torch.cumsum(counts, 0) - counts
        heads = torch.arange(Hkv, device=dev)[:, None].expand(Hkv, R)
        out = []
        for li in range(L):
            c = cnt[li]
            Lmax = ns + R + int(c.max())
            k = torch.zeros(1, Hkv, Lmax, D, dtype=bf, device=dev)
            v = torch.zeros_like(k)
            k[0, :, :ns], v[0, :, :ns] = sk[li], sv[li]
            a, b = int(first_all[li * Hkv]), int(first_all[li * Hkv] + c.sum())
            if b > a:
                h = seg[a:b] - li * Hkv
                slot = torch.arange(a, b, device=dev) - first_all[seg[a:b]] + ns
                k[0, h, slot], v[0, h, slot] = mk[a:b], mv[a:b]
            rslot = ns + c[:, None] + torch.arange(R, device=dev)[None, :]  # recent window after the middle
            k[0, heads, rslot], v[0, heads, rslot] = rk[li], rv[li]
            if bool((c == c[0]).all()):
                out.append((k.contiguous(), v.contiguous()))
            else:  # only with head-adaptive budgets (uniform off)
                mask = torch.arange(Lmax, device=dev)[None, :] < (ns + R + c)[:, None]
                out.append((k, v, mask[None]))
        return out

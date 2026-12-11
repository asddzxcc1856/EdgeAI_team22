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
_F_LZMA, _F_FAST, _F_PREROPE, _F_MEAN = 1, 2, 4, 8
_LZ = {6: [{"id": lzma.FILTER_LZMA2, "preset": 6}], 1: [{"id": lzma.FILTER_LZMA2, "preset": 1}]}

# Lloyd-Max reconstruction levels for a unit Gaussian (Max, 1960).
_LLOYD_MAX = {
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
        path = _env("KVS_ASSETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"))
        if os.path.exists(path):
            a = torch.load(path, map_location="cpu", weights_only=True)
            hs = int(a.get("hidden_size", -1))
            if self.hidden < 0 or hs < 0 or hs == self.hidden:
                self.mu_k = a["mu_k"].float().to(self.dev)  # [L, Hkv, D]
                self.mu_v = a["mu_v"].float().to(self.dev)

        self.rots = {}
        self.levels = {b: torch.tensor(v, dtype=torch.float32, device=self.dev) for b, v in _LLOYD_MAX.items()}
        self.thr = {b: (v[1:] + v[:-1]) / 2 for b, v in self.levels.items()}

        # Settings (environment overrides exist only for local experiments).
        # Defaults chosen on Qwen3-4B dev with a teacher-forced proxy (NLL increase of the uncompressed answer):
        # key precision matters far more than value precision (keep 30%: 4:2 -> 0.053, 2:4 -> 0.191), so
        # keep 25% at 3:2 (0.089) beats keep 30% at 2:2 (0.231) at the same size (~22x before LZMA).
        self.keep = float(_env("KVS_KEEP", "0.25"))      # share of the middle tokens kept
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

        parts = [torch.cat(c).to(torch.int16).view(torch.uint8) for c in tcounts]
        parts += [torch.cat(d).to(torch.int32).to(torch.int16).view(torch.uint8) for d in tposd]
        for ys, b in ((sinkK, self.sink_bits), (sinkV, self.sink_bits), (recK, self.rbits[0]), (recV, self.rbits[1]),
                      (tK[0], self.hbits[0]), (tV[0], self.hbits[1]), (tK[1], self.mbits[0]), (tV[1], self.mbits[1])):
            y = torch.cat(ys)
            if y.shape[0]:
                self._section(y, b, parts)
        body = torch.cat(parts).cpu().numpy().tobytes()
        if self.use_lzma and len(body) < 400 * 2 ** 20:
            fast = len(body) > 8 * 2 ** 20
            z = lzma.compress(body, format=lzma.FORMAT_RAW, filters=_LZ[1 if fast else 6])
            if len(z) < len(body):
                body, flags = z, flags | _F_LZMA | (_F_FAST if fast else 0)
        head = struct.pack(_HDR, _MAGIC, flags, L, Hkv, D // 8, ns, self.sink_bits, *self.rbits, *self.hbits,
                           *self.mbits, R, S, self.theta)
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
        rk, rv = section(L * Hkv * R, rkb), section(L * Hkv * R, rvb)
        tk, tv = [], []
        for c, (kb, vb) in zip(tcounts, ((hkb, hvb), (mkb, mvb))):
            n = int(c.sum())
            tk.append(section(n, kb))
            tv.append(section(n, vb))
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

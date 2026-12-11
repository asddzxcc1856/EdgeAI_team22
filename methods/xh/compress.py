"""Query-agnostic KV compression: KVzip-style token selection + cross-head transform coding.

Selection as methods/tc (reconstruction-attention importance per (layer, kv-head, token), optional value-norm
weighting, global top KEEP). A token is stored for a whole layer if any head selected it (union), so all 8 heads of
the layer can be coded jointly: pre-RoPE K (and V) of the 8 heads form one 1024-d vector, projected on a fixed
per-layer PCA basis (top R components, metric-weighted: query energy for K, W_o^T W_o blocks for V) from assets.pt;
per-sample component mean/std, greedy water-filling of a per-vector bit budget, Gaussian Lloyd-Max levels.
decompress(): unpack, inverse transform, re-apply RoPE; optional per-head masks restore per-head selection.
"""
import math
import os
import time
import zlib

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---- config ----
KEEP = 0.13           # fraction of (layer, kv-head, token) entries kept, besides forced tokens
K_BUDGET = 1024       # bits per kept 1024-d K vector (8 heads x 128) of one layer
V_BUDGET = 1024       # bits per kept 1024-d V vector
HEAD_MASK = True      # True: each head only sees the tokens it selected (union is stored for coding)
LEN_ALPHA = 0.0       # budgets scale by (LEN_REF / S) ** LEN_ALPHA (short contexts are cheap in the pooled ratio)
LEN_REF = 16000
B_MAX = 3072
KEEP_ALPHA = 0.0      # keep fractions scale by (LEN_REF / S) ** KEEP_ALPHA, capped at KEEP_MAX in total
KEEP_MAX = 0.5
LAYER_SHARED = False  # token selection shared by all kv-heads of a layer (score = max over heads)
VNORM = 0.0           # importance *= ||v||^VNORM (value-norm aware selection)
ZLIB = False          # zlib the packed code bytes (lossless)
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


def _nbytes(M, b):
    return (M * b + 7) // 8


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.last_stats = None
        dev = next(model.parameters()).device if model is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ASSETS)
        a = torch.load(path, map_location=dev)
        self.Uk = a["Uk"].float()                                         # [36, R, 1024]
        self.swk = a["wk"].float().sqrt()                                 # [36, 1024]
        self.mk = a["mk"].float()
        self.Uv = a["Uv"].float()
        self.Mv = a["Mv"].float()                                         # [36, 8, 128, 128] sqrt metric blocks
        self.Mvi = torch.linalg.inv(self.Mv.double()).float()
        self.mv = a["mv"].float()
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

    # ------------------------------------------------------------------ coding helpers
    def _alloc(self, var, budget):
        """var [36, R] -> integer bits [36, R], sum = budget per layer (greedy water-filling)."""
        g = var[..., None] * self.gain                                    # [36, R, MAXB]
        flat = g.flatten(1)
        idx = flat.topk(min(budget, flat.shape[-1]), dim=-1).indices
        sel = torch.zeros_like(flat, dtype=torch.bool).scatter_(-1, idx, True)
        return sel.view_as(g).sum(-1).to(torch.uint8)

    def _fwd(self, which, li, X):
        """X [S, 1024] (pre-RoPE K or V, heads concatenated) -> Y [S, R]"""
        if which == "k":
            return ((X - self.mk[li]) * self.swk[li]) @ self.Uk[li].T
        Z = torch.einsum("shd,hde->she", (X - self.mv[li]).view(-1, N_KV, HD), self.Mv[li]).reshape(-1, N_KV * HD)
        return Z @ self.Uv[li].T

    def _inv(self, which, li, Y):
        if which == "k":
            return (Y @ self.Uk[li]) / self.swk[li] + self.mk[li]
        Z = (Y @ self.Uv[li]).view(-1, N_KV, HD)
        return torch.einsum("shd,hde->she", Z, self.Mvi[li]).reshape(-1, N_KV * HD) + self.mv[li]

    def _encode(self, getX, which, keep, budget):
        """getX(li) -> [S, 1024]; keep [36, S] (tokens coded per layer) -> dict"""
        dev = keep.device
        R = self.Uk.shape[1]
        mean = torch.zeros(N_LAYERS, R, device=dev)
        var = torch.zeros_like(mean)
        for li in range(N_LAYERS):
            Y = self._fwd(which, li, getX(li)[keep[li]])
            mu = Y.mean(0) if (STORE_MEAN and Y.shape[0]) else torch.zeros(R, device=dev)
            var[li] = ((Y - mu) ** 2).mean(0) if Y.shape[0] else 0
            mean[li] = mu
        mean16 = mean.half()
        sd16 = var.sqrt().clamp_min(1e-6).half()
        bits = self._alloc(sd16.float() ** 2, budget)
        chunks = []
        for li in range(N_LAYERS):
            Y = self._fwd(which, li, getX(li)[keep[li]])
            Z = (Y - mean16[li].float()) / sd16[li].float()
            for b in range(1, MAXB + 1):
                cm = bits[li] == b
                if not bool(cm.any()):
                    continue
                chunks.append(_packbits(torch.bucketize(Z[:, cm].contiguous().flatten(), self.mid[b]), b))
        data = torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.uint8, device=dev)
        return {"m": mean16 if STORE_MEAN else None, "s": sd16, "b": bits, "d": data}

    def _decode_layer(self, enc, which, n, li, off):
        """-> (X [n, 1024] for the n coded tokens of layer li, new offset)"""
        dev = enc["s"].device
        R = enc["s"].shape[1]
        Z = torch.zeros(n, R, device=dev)
        for b in range(1, MAXB + 1):
            cm = enc["b"][li] == b
            nc = int(cm.sum())
            if not nc:
                continue
            M = n * nc
            nb = _nbytes(M, b)
            q = _unpackbits(enc["d"][off:off + nb], M, b)
            off += nb
            Z[:, cm] = self.lv[b][q.long()].view(n, nc)
        mean = enc["m"][li].float() if enc["m"] is not None else torch.zeros(R, device=dev)
        Y = Z * enc["s"][li].float() + mean
        return self._inv(which, li, Y), off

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
        smax, _ = self._score(kv, rep + ids[start:], S)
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
        keep_frac = KEEP
        if KEEP_ALPHA:
            keep_frac = min(KEEP * max(1.0, (LEN_REF / S) ** KEEP_ALPHA), KEEP_MAX)
        sc = (LEN_REF / S) ** LEN_ALPHA if LEN_ALPHA else 1.0
        kb, vb = min(B_MAX, int(round(K_BUDGET * sc))), min(B_MAX, int(round(V_BUDGET * sc)))
        flat = s.flatten()
        k = min(flat.numel(), int(round(keep_frac * nfree)) + nforced)
        thr = flat.topk(max(1, k)).values[-1]
        hk = s >= thr                                                        # [36, 8, S] per-head selection
        keep = hk.any(1)                                                     # [36, S] union per layer
        nraw = min(N_RAW, S)
        kc = keep.clone()
        kc[:, :nraw] = False
        cos, sin = _rope_cs(torch.arange(S, device=dev), self.inv_freq)

        def getK(li):
            k_ = kv[li][0][0].float()
            return (k_ * cos - _rot_half(k_) * sin).transpose(0, 1).reshape(S, N_KV * HD)

        ek = self._encode(getK, "k", kc, kb)
        ev = self._encode(lambda li: kv[li][1][0].float().transpose(0, 1).reshape(S, N_KV * HD), "v", kc, vb)
        out = {"S": S, "nraw": nraw, "keep": _zpack(keep[:, None].expand(-1, N_KV, -1)[:, :1].contiguous()),
               "kr": torch.stack([kv[li][0][0, :, :nraw] for li in range(N_LAYERS)]),
               "vr": torch.stack([kv[li][1][0, :, :nraw] for li in range(N_LAYERS)]),
               "k": ek, "v": ev}
        if HEAD_MASK:
            out["hm"] = _zpack(hk & keep[:, None])
        torch.cuda.synchronize()
        self.last_stats = dict(kept_frac=round(float(hk.float().mean()), 4), union_frac=round(float(keep.float().mean()), 4),
                               t_score=round(t1 - t0, 2), t_quant=round(time.time() - t1, 2))
        return out

    @torch.no_grad()
    def decompress(self, c):
        S, nraw = int(c["S"]), int(c["nraw"])
        dev = c["kr"].device
        by = torch.tensor(list(zlib.decompress(bytes(c["keep"].cpu().tolist()))), dtype=torch.uint8, device=dev)
        bits = ((by.to(torch.int32)[:, None] >> torch.arange(8, device=dev, dtype=torch.int32)) & 1).flatten()
        keep = bits[:N_LAYERS * S].view(N_LAYERS, S).bool()
        hm = _zunpack(c["hm"], S, dev) if "hm" in c else None
        cos, sin = _rope_cs(torch.arange(S, device=dev), self.inv_freq)
        ko = vo = 0
        out = []
        for li in range(N_LAYERS):
            pos = torch.nonzero(keep[li]).flatten()                          # kept positions, ascending
            coded = pos[pos >= nraw]
            n = coded.numel()
            Kx, ko = self._decode_layer(c["k"], "k", n, li, ko)
            Vx, vo = self._decode_layer(c["v"], "v", n, li, vo)
            L = pos.numel()
            K = torch.empty(N_KV, L, HD, device=dev)
            V = torch.empty(N_KV, L, HD, device=dev)
            nr = L - n
            K[:, :nr] = c["kr"][li][:, :nr].float()
            V[:, :nr] = c["vr"][li][:, :nr].float()
            Kp = Kx.view(n, N_KV, HD).transpose(0, 1)
            K[:, nr:] = Kp * cos[coded] + _rot_half(Kp) * sin[coded]
            V[:, nr:] = Vx.view(n, N_KV, HD).transpose(0, 1)
            if hm is not None:
                M = hm[li][:, pos]                                           # [8, L]
                if bool(M.all()):
                    out.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16)))
                else:
                    out.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16), M[None]))
            else:
                out.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16)))
        return out

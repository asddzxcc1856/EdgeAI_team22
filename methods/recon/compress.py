"""Query-agnostic KV compression via context reconstruction (KVzip-style scoring) + quantization.

The grader compresses the cache of the *context only*; the question is fed after decompress, so token importance
must not depend on the question. compress() runs the model (allowed) on a "repeat the previous context" prompt
followed by the context itself, teacher-forced, on top of the full cache; a token is important if the queries that
reconstruct the context attend to it. The most important (layer, kv-head, token) entries are kept, quantized
(Hadamard rotation + packed 2/3/4-bit), plus an optional per-head compensation token for the dropped mass.
decompress(): unpack/dequantize only (no model use); returns (K, V) or (K, V, mask) per layer.
"""
import math
import time

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---- config ----
KEEP = 0.2            # fraction of (layer, kv-head, token) entries kept, besides forced tokens
SELECT = "head"       # "head": per head (bool mask) | "head_pad"/"head_eq": per head, equal count per layer (no
                      # mask; pad = every head filled to the layer max, eq = layer mean) | "layer": same tokens per layer
ALLOC = "global"      # "global": top KEEP over all layers | "per_layer": KEEP in every layer | "abs": score >= TAU
TAU = 0.01
K_BITS = 4
V_BITS = 4
VNORM = 0.0           # importance *= ||v||^VNORM (value-norm aware scoring)
COMP = False          # per-(layer, head) compensation token for the dropped entries
N_SINK = 4
KEEP_LAST = 16
CHUNK = 2048          # tokens per attention/MLP chunk in the scoring pass
SCORE_SUB = 256       # queries per attention block in the scoring pass
N_QCOMP = 512         # reconstruction queries used to fit the compensation token
REPEAT_TEXT = "\n\nRepeat the previous context exactly."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# ----------------

N_LAYERS, N_KV, N_Q, HD = 36, 8, 32, 128
GRP = N_Q // N_KV
EOS = (151645, 151643)


def _hadamard(n, device):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


_H = {}


def _rot(x, inverse=False):
    dev = x.device
    if dev not in _H:
        _H[dev] = _hadamard(HD, dev)
    h = _H[dev]
    return x.float() @ (h.T if inverse else h)


def _pack(q, bits):
    """q uint8 [N,128] with values < 2**bits -> uint8 [N, 16*bits]"""
    n = q.shape[0]
    if bits in (1, 2, 4, 8):
        per = 8 // bits
        q = q.view(n, HD // per, per)
        out = torch.zeros(n, HD // per, dtype=torch.uint8, device=q.device)
        for i in range(per):
            out |= q[:, :, i] << (i * bits)
        return out
    # generic (e.g. 3 bits): groups of 8 values -> `bits` bytes
    g = q.view(n, HD // 8, 8).to(torch.int32)
    w = torch.zeros(n, HD // 8, dtype=torch.int32, device=q.device)
    for i in range(8):
        w |= g[:, :, i] << (i * bits)
    return torch.stack([((w >> (8 * j)) & 255).to(torch.uint8) for j in range(bits)], -1).view(n, HD // 8 * bits)


def _unpack_bits(p, bits):
    n = p.shape[0]
    m = (1 << bits) - 1
    if bits in (1, 2, 4, 8):
        per = 8 // bits
        return torch.stack([(p >> (i * bits)) & m for i in range(per)], dim=-1).view(n, HD)
    b = p.view(n, HD // 8, bits).to(torch.int32)
    w = torch.zeros(n, HD // 8, dtype=torch.int32, device=p.device)
    for j in range(bits):
        w |= b[:, :, j] << (8 * j)
    return torch.stack([(w >> (i * bits)) & m for i in range(8)], -1).view(n, HD).to(torch.uint8)


QMODE = "lloyd"   # lloyd (Gaussian Lloyd-Max levels, per-vector mean/std) | minmax
_LEVELS = {  # Lloyd-Max levels for N(0,1); used only where they beat min/max on rotated KV vectors
    2: [0.4528, 1.5104],
}
_LV = {}


def _levels(bits, dev):
    key = (bits, dev)
    if key not in _LV:
        pos = torch.tensor(_LEVELS[bits], device=dev)
        lv = torch.cat([-pos.flip(0), pos])
        _LV[key] = (lv, (lv[1:] + lv[:-1]) / 2)
    return _LV[key]


def _quant(x, bits):
    """x [N,128] -> packed representation (Hadamard-rotated, per-vector scale)."""
    if bits >= 16:
        return (x.to(torch.bfloat16),)
    x = _rot(x)
    n = x.shape[0]
    if QMODE == "lloyd" and bits in _LEVELS:
        mu16 = x.mean(-1).half()
        sd16 = (x - mu16.float()[:, None]).pow(2).mean(-1).sqrt().clamp_min(1e-6).half()
        z = (x - mu16.float()[:, None]) / sd16.float()[:, None]
        lv, mid = _levels(bits, x.device)
        q = torch.bucketize(z, mid).to(torch.uint8)
        return _pack(q, bits), mu16, sd16
    if bits == 1:
        sc16 = x.abs().mean(-1).half()
        return _pack((x > 0).to(torch.uint8), 1), sc16
    mn = x.amin(-1, keepdim=True)
    mx = x.amax(-1, keepdim=True)
    qmax = (1 << bits) - 1
    mn16 = mn.half()
    sc16 = ((mx - mn) / qmax).clamp_min(1e-6).half()
    q = torch.round((x - mn16.float()) / sc16.float()).clamp_(0, qmax).to(torch.uint8)
    return _pack(q, bits), mn16.view(n), sc16.view(n)


def _dequant(t, bits):
    if bits >= 16:
        return t[0].float()
    if QMODE == "lloyd" and bits in _LEVELS:
        packed, mu, sd = t
        lv, _ = _levels(bits, packed.device)
        z = lv[_unpack_bits(packed, bits).long()]
        return _rot(z * sd.float()[:, None] + mu.float()[:, None], inverse=True)
    if bits == 1:
        packed, sc = t
        q = _unpack_bits(packed, 1).float()
        return _rot((q * 2 - 1) * sc.float()[:, None], inverse=True)
    packed, mn, sc = t
    q = _unpack_bits(packed, bits).float()
    x = q * sc.float()[:, None] + mn.float()[:, None]
    return _rot(x, inverse=True)


def _qbytes(bits):
    if bits >= 16:
        return 2 * HD
    return HD * bits // 8 + (4 if (QMODE == "lloyd" and bits in _LEVELS) or bits != 1 else 2)

def _unpack(c):
    """compressed dict -> list of (K [1,8,L,128] bf16, V, mask [1,8,L])"""
    counts = c["n"].long()  # [36, 8] (incl. compensation token if present)
    kb, vb = int(c["kb"]), int(c["vb"])
    kk = _dequant(c["k"], kb)
    vv = _dequant(c["v"], vb)
    dev = kk.device
    has_c = "ck" in c
    out = []
    off = 0
    for li in range(N_LAYERS):
        cnt = counts[li]
        tot = int(cnt.sum())
        L = max(int(cnt.max()) + (1 if has_c else 0), 1)
        ar = torch.arange(L, device=dev)[None, :]
        mask = ar < cnt[:, None]
        K = torch.zeros(N_KV, L, HD, device=dev)
        V = torch.zeros(N_KV, L, HD, device=dev)
        K[mask] = kk[off:off + tot]
        V[mask] = vv[off:off + tot]
        off += tot
        if has_c:
            cm = ar == cnt[:, None]
            K[cm] = c["ck"][li].float()
            V[cm] = c["cv"][li].float()
            mask = mask | cm
        out.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16), mask[None]))
    return out


def _layers_out(c):
    # omit the mask where every head sees every position
    return [(K, V) if bool(M.all()) else (K, V, M) for K, V, M in _unpack(c)]


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.last_stats = None

    # ------------------------------------------------------------------ scoring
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

    # ------------------------------------------------------------------ compensation
    @torch.no_grad()
    def _compensation(self, kv, Qc, keep):
        """Per (layer, kv-head) synthetic token standing in for all dropped tokens (fit on reconstruction queries)."""
        dev = keep.device
        ck = torch.zeros(N_LAYERS, N_KV, HD, device=dev)
        cv = torch.zeros(N_LAYERS, N_KV, HD, device=dev)
        for li in range(N_LAYERS):
            Q = Qc[li]
            T = Q.shape[0]
            Qh = Q.view(T, N_KV, GRP, HD).permute(1, 0, 2, 3).reshape(N_KV, T * GRP, HD)
            scale = self.model.model.layers[li].self_attn.scaling
            lg = torch.matmul(Qh.to(torch.bfloat16), kv[li][0][0].transpose(1, 2)).float() * scale
            drop = ~keep[li]
            lseA = torch.logsumexp(lg, -1)
            lg.masked_fill_(~drop[:, None, :], float("-inf"))
            lseD = torch.logsumexp(lg, -1)
            w = torch.exp(lseD - lseA).nan_to_num(0.0)
            pD = torch.softmax(lg, -1).nan_to_num(0.0)
            del lg
            oD = torch.matmul(pD.to(torch.bfloat16), kv[li][1][0]).float()
            del pD
            ws = w.sum(1).clamp_min(1e-12)
            cv[li] = (w[..., None] * oD).sum(1) / ws[:, None]
            sw = w.sqrt()
            A = Qh * sw[..., None] * scale
            bb = torch.where(torch.isfinite(lseD), lseD, torch.zeros_like(lseD)) * sw
            AtA = A.transpose(1, 2) @ A
            lam = 1e-3 * AtA.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-6)
            AtA = AtA + lam[:, None, None] * torch.eye(HD, device=dev)
            ck[li] = torch.linalg.solve(AtA, A.transpose(1, 2) @ bb[..., None])[..., 0]
        return ck, cv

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
        smax, Qc = self._score(kv, rep + ids[start:], S)
        torch.cuda.synchronize()
        t1 = time.time()
        if VNORM:
            vn = torch.stack([kv[li][1][0].float().norm(dim=-1) for li in range(N_LAYERS)])   # [36, 8, S]
            smax = smax * vn.pow(VNORM)
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:N_SINK] = True
        forced[max(0, S - KEEP_LAST):] = True
        if SELECT == "layer":
            s = smax.amax(1)                                   # [36, S]
        else:
            s = smax                                           # [36, 8, S]
        s = s.masked_fill(forced, float("inf"))
        nfree = s[..., 0].numel() * max(0, S - int(forced.sum()))
        k = int(round(KEEP * nfree)) + int(forced.sum()) * s[..., 0].numel()
        sq = s[torch.isfinite(s)].float()
        qs = torch.quantile(sq[torch.randperm(sq.numel(), device=dev)[:1000000]],
                            torch.tensor([0.8, 0.85, 0.9, 0.93, 0.95, 0.97], device=dev)).tolist()
        if ALLOC == "abs":
            keep = s >= TAU
        elif ALLOC == "global":
            flat = s.flatten()
            k = max(1, min(k, flat.numel()))
            thr = flat.topk(k).values[-1]
            keep = s >= thr
        else:
            kk = max(1, min(S, int(round(KEEP * (S - int(forced.sum())))) + int(forced.sum())))
            idx = s.topk(kk, dim=-1).indices
            keep = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)
        if SELECT == "layer":
            keep = keep[:, None, :].expand(-1, N_KV, -1)
        keep = keep | forced
        if SELECT in ("head_pad", "head_eq"):
            # same count for every head of a layer -> no mask needed at decode time
            cnt = keep.sum(-1)                                                     # [36, 8]
            Ls = cnt.amax(-1) if SELECT == "head_pad" else cnt.float().mean(-1).round().long()
            keep = torch.zeros_like(keep)
            for li in range(N_LAYERS):
                idx = s[li].topk(int(Ls[li]), dim=-1).indices
                keep[li].scatter_(-1, idx, True)
        out = {"n": keep.sum(-1).to(torch.int16), "kb": K_BITS, "vb": V_BITS,
               "k": _quant(torch.cat([kv[li][0][0][keep[li]] for li in range(N_LAYERS)]), K_BITS),
               "v": _quant(torch.cat([kv[li][1][0][keep[li]] for li in range(N_LAYERS)]), V_BITS)}
        torch.cuda.synchronize()
        t2 = time.time()
        if COMP:
            ck, cv = self._compensation(kv, Qc, keep)
            out["ck"], out["cv"] = ck.to(torch.bfloat16), cv.to(torch.bfloat16)
        torch.cuda.synchronize()
        self.last_stats = dict(kept_frac=round(float(keep.float().mean()), 4), q=[round(x, 5) for x in qs], t_score=round(t1 - t0, 2),
                               t_quant=round(t2 - t1, 2), t_comp=round(time.time() - t2, 2))
        return out

    def decompress(self, c):
        return _layers_out(c)

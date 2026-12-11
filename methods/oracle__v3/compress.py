"""Oracle-guided, self-verifying KV compression.

compress():
  1. Oracle decode: greedily generate the answer with the FULL KV cache (running the model is allowed in
     compress()), recording for every (layer, kv-head) how much attention each prompt token receives from the
     generated tokens' queries.
  2. Candidate compressions: per (layer, head) keep the smallest set of prompt tokens covering a fraction `tau`
     of that attention mass (+ attention-sink and last prompt tokens), quantize them (Hadamard rotation + packed
     2/4-bit), for several (tau, bits) settings sorted by size.
  3. Verification: decode again on each candidate's *decompressed* cache and accept the smallest candidate whose
     greedy output reproduces the full-cache output token-for-token (binary search, time-boxed).
decompress():
  * unpack/dequantize, scatter per head into a padded [1, 8, L, 128] tensor + bool mask (no model use).
Only prompt-token K/V subsets are stored; no generated tokens/answers are stored.
"""
import math
import time

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

# ---- config ----
GEN_MAX = 128            # tokens simulated in oracle / verification decodes
TAUS = [0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995]   # mass-coverage candidates ("tau")
THRS = [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002]  # max-attn threshold ("thr")
CHEAP_BITS = [(2, 2), (3, 3), (2, 3), (3, 2), (2, 4), (4, 2), (3, 4), (4, 3)]  # tried after a 4/4 pass
CHEAP_DENSER = 2   # also try cheaper bits on up to this many denser thr levels
CAP_RATIO = 0      # if >0: never spend more than orig/CAP_RATIO bytes on a sample (best unverified candidate instead)
CRITS = ("tau", "thr")
BITS = [(2, 2), (4, 4)]
FALLBACK = ("tau", 0.999, 16, 16)
MIN_KEEP = 1             # min non-forced tokens per head
N_SINK = 1
KEEP_LAST = 4
POOL = 1
SEG_MIN = 2048           # unmasked caches longer than this use copy-free two-segment attention (fp32)
TIME_BUDGET = 30.0       # seconds for the whole compress() call before giving up on further verification
VERIFY = True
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
    counts = c["n"].long()  # [36, 8]
    kb, vb = int(c["kb"]), int(c["vb"])
    kk = _dequant(c["k"], kb)
    vv = _dequant(c["v"], vb)
    dev = kk.device
    out = []
    off = 0
    for li in range(N_LAYERS):
        cnt = counts[li]
        tot = int(cnt.sum())
        L = max(int(cnt.max()), 1)
        mask = torch.arange(L, device=dev)[None, :] < cnt[:, None]
        K = torch.zeros(N_KV, L, HD, device=dev)
        V = torch.zeros(N_KV, L, HD, device=dev)
        K[mask] = kk[off:off + tot]
        V[mask] = vv[off:off + tot]
        off += tot
        out.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16), mask[None]))
    return out


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def _decode(self, layers, first_tok, start_pos, n_steps, record=None, ref=None):
        """Greedy decode on top of per-layer prompt caches; returns the n_steps produced tokens.

        layers: list of (K [1,8,L,128] bf16, V, mask [1,8,L] or None). Feeds first_tok at start_pos, then the
        produced tokens. record(li, p[8,L]) gets per-kv-head attention (max over its query heads) to the prompt
        part. ref: stop at the first produced token that differs from ref.
        """
        mdl = self.model.model
        dev = layers[0][0].device
        bufs = []
        for K, V, M in layers:
            L = K.shape[2]
            if M is None and L > SEG_MIN:
                # segment mode: keep the prompt K/V as-is (no copy); generated tokens go to a small buffer
                kb = torch.empty(1, N_KV, n_steps, HD, dtype=torch.bfloat16, device=dev)
                bufs.append(("seg", K, V, kb, torch.empty_like(kb), L))
                continue
            kb = torch.empty(1, N_KV, L + n_steps, HD, dtype=torch.bfloat16, device=dev)
            vb = torch.empty_like(kb)
            kb[:, :, :L] = K
            vb[:, :, :L] = V
            mb = None
            if M is not None and not bool(M.all()):
                mb = torch.ones(1, N_KV, L + n_steps, dtype=torch.bool, device=dev)
                mb[:, :, :L] = M
                mb = mb.repeat_interleave(GRP, dim=1)[:, :, None, :]
            bufs.append(("buf", kb, vb, mb, None, L))
        out = []
        tok = first_tok
        for t in range(n_steps):
            pos = start_pos + t
            h = mdl.embed_tokens(torch.tensor([[tok]], device=dev))
            cos, sin = mdl.rotary_emb(h, torch.tensor([[pos]], device=dev))
            for li, layer in enumerate(mdl.layers):
                att = layer.self_attn
                mode, A1, A2, A3, A4, L = bufs[li]
                res = h
                x = layer.input_layernorm(h)
                q = att.q_norm(att.q_proj(x).view(1, 1, N_Q, HD)).transpose(1, 2)
                k = att.k_norm(att.k_proj(x).view(1, 1, N_KV, HD)).transpose(1, 2)
                v = att.v_proj(x).view(1, 1, N_KV, HD).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if mode == "seg":
                    Kp, Vp, kg, vg = A1, A2, A3, A4
                    kg[:, :, t] = k[:, :, 0]
                    vg[:, :, t] = v[:, :, 0]
                    qg = q[0].view(N_KV, GRP, HD).float()
                    lp = torch.einsum("hgd,hld->hgl", qg, Kp[0].float()) * att.scaling
                    lgn = torch.einsum("hgd,hld->hgl", qg, kg[0, :, :t + 1].float()) * att.scaling
                    pr = torch.cat([lp, lgn], -1).softmax(-1)
                    if record is not None:
                        record(li, pr[:, :, :L].amax(1))
                    o = torch.einsum("hgl,hld->hgd", pr[:, :, :L], Vp[0].float())
                    o = o + torch.einsum("hgl,hld->hgd", pr[:, :, L:], vg[0, :, :t + 1].float())
                    o = o.to(torch.bfloat16).view(1, N_Q, 1, HD)
                else:
                    kb, vb, mb = A1, A2, A3
                    n = L + t + 1
                    kb[:, :, L + t] = k[:, :, 0]
                    vb[:, :, L + t] = v[:, :, 0]
                    Kc, Vc = kb[:, :, :n], vb[:, :, :n]
                    if record is not None:
                        lg = torch.einsum("hgd,hld->hgl", q[0].view(N_KV, GRP, HD), Kc[0]).float() * att.scaling
                        if mb is not None:
                            lg = lg.masked_fill(~mb[0, ::GRP, 0, :n][:, None, :], float("-inf"))
                        record(li, lg.softmax(-1)[:, :, :L].amax(1))
                    if mb is None:
                        o = F.scaled_dot_product_attention(q, Kc, Vc, scale=att.scaling, enable_gqa=True)
                    else:
                        o = F.scaled_dot_product_attention(q, Kc.repeat_interleave(GRP, 1), Vc.repeat_interleave(GRP, 1),
                                                           attn_mask=mb[:, :, :, :n], scale=att.scaling)
                o = o.transpose(1, 2).reshape(1, 1, N_Q * HD)
                h = res + att.o_proj(o)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            tok = int(self.model.lm_head(mdl.norm(h))[0, -1].argmax())
            out.append(tok)
            if ref is not None and (t >= len(ref) or tok != ref[t]):
                break
            if tok in EOS:
                break
        del bufs
        return out

    # ------------------------------------------------------------------ compress
    @torch.no_grad()
    def compress(self, kv, queries, info):
        t0 = time.time()
        S = kv[0][0].shape[2]
        dev = kv[0][0].device
        ids = info["input_ids"][0]
        # step A: first answer token = model prediction at the last prompt position (cache = prompt[:-1])
        first_tok = self._decode([(k[:, :, :S - 1], v[:, :, :S - 1], None) for k, v in kv], int(ids[-1]), S - 1, 1)[0]
        # step B: oracle decode on the full cache, recording attention
        smax = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        ssum = torch.zeros(N_LAYERS, N_KV, S, device=dev)

        def rec(li, p):
            torch.maximum(smax[li], p, out=smax[li])
            ssum[li] += p

        full = [(k, v, None) for k, v in kv]
        oracle = [] if first_tok in EOS else self._decode(full, first_tok, S, GEN_MAX, record=rec)
        del full
        t_oracle = time.time() - t0
        # step C: candidate selections
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:N_SINK] = True
        forced[max(0, S - KEEP_LAST):] = True
        s = smax
        if POOL > 1:
            s = F.max_pool1d(s.view(-1, 1, S), POOL, stride=1, padding=POOL // 2).view(N_LAYERS, N_KV, S)
        s = s.masked_fill(forced, -1.0)
        mass = ssum.masked_fill(forced, 0.0)
        order = s.argsort(-1, descending=True)
        cum = mass.gather(-1, order).cumsum(-1)
        tot = cum[..., -1:].clamp_min(1e-12)
        n_forced = int(forced.sum())
        ar = torch.arange(S, device=dev)

        top_min = torch.zeros(N_LAYERS, N_KV, S, dtype=torch.bool, device=dev)
        if MIN_KEEP > 0:
            top_min.scatter_(-1, order[..., :MIN_KEEP], True)

        def keep_mask(crit, val):
            if crit == "tau":
                need = ((cum < val * tot).sum(-1) + 1).clamp(min=MIN_KEEP, max=S - n_forced)
                keep = torch.zeros(N_LAYERS, N_KV, S, dtype=torch.bool, device=dev)
                keep.scatter_(-1, order, ar[None, None, :] < need[..., None])
            else:
                keep = (s >= val) | top_min
            return keep | forced

        def make(crit, val, kb, vb):
            keep = keep_mask(crit, val)
            counts = keep.sum(-1)
            ks = torch.cat([kv[li][0][0][keep[li]] for li in range(N_LAYERS)])
            vs = torch.cat([kv[li][1][0][keep[li]] for li in range(N_LAYERS)])
            return {"n": counts.to(torch.int16), "kb": kb, "vb": vb, "k": _quant(ks, kb), "v": _quant(vs, vb)}

        def est_bytes(crit, val, kb, vb):
            return int(keep_mask(crit, val).sum()) * (_qbytes(kb) + _qbytes(vb))

        if not oracle:
            return make("thr", 0.01, 4, 4)
        ref = oracle
        cache = {}

        def ok(key):
            if key not in cache:
                c = make(*key)
                got = self._decode(_unpack(c), first_tok, S, len(ref), ref=ref)
                cache[key] = (got == ref, c)
            return cache[key][0]

        def timeout():
            return time.time() - t0 > TIME_BUDGET

        orig_bytes = N_LAYERS * 2 * N_KV * S * HD * 2
        cap = orig_bytes / CAP_RATIO if CAP_RATIO > 0 else float("inf")

        def fits(key):
            return est_bytes(*key) <= cap

        # phase 1: binary search on the (monotone) threshold family at 4/4 bits
        fam = [("thr", t, 4, 4) for t in sorted(THRS, reverse=True)]
        fam = [k for k in fam if fits(k)] or fam[:1]
        lo, hi = 0, len(fam)  # hi == len -> none passed
        while lo < hi and not timeout():
            mid = (lo + hi) // 2
            if ok(fam[mid]):
                hi = mid
            else:
                lo = mid + 1
        best = fam[hi] if hi < len(fam) and cache.get(fam[hi], (False,))[0] else None
        if best is not None:
            # phase 2: cheaper bit widths at the same / slightly denser selections
            tries = []
            for j in range(hi, min(hi + 1 + CHEAP_DENSER, len(fam))):
                for kb, vb in CHEAP_BITS:
                    key = ("thr", fam[j][1], kb, vb)
                    tries.append((est_bytes(*key), key))
            for nb, key in sorted(tries):
                if timeout():
                    break
                if nb >= est_bytes(*best):
                    break
                if ok(key):
                    best = key
                    break
        else:
            # phase 3: mass-coverage family at 4/4, then the bf16 fallback
            fam = [k for k in (("tau", t, 4, 4) for t in TAUS) if fits(k)]
            for key in fam:
                if timeout():
                    break
                if ok(key):
                    best = key
                    break
        if best is None:
            if CAP_RATIO > 0:
                # largest candidate under the cap (unverified, best effort)
                pool = [("thr", t, kb, vb) for t in THRS for kb, vb in [(4, 4), (3, 3), (2, 2)]]
                pool += [("tau", t, 4, 4) for t in TAUS]
                fitting = [(est_bytes(*k), k) for k in pool if fits(k)]
                best = max(fitting)[1] if fitting else ("thr", max(THRS), 2, 2)
            else:
                best = FALLBACK
        self.last_stats = dict(t_oracle=round(t_oracle, 2), t_total=round(time.time() - t0, 2), n_oracle=len(oracle),
                               choice=list(best), n_tries=len(cache), est_bytes=est_bytes(*best))
        return cache[best][1] if best in cache else make(*best)

    # ------------------------------------------------------------------ decompress
    @torch.no_grad()
    def decompress(self, c):
        return _unpack(c)

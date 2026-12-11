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
import re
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
COMP_ORDER = (True, False)  # try with compensation token first, then without
MARGIN = 0.0       # >0: accept a candidate only if every step's logit margin >= min(MARGIN, MARGIN_REL * oracle margin)
MARGIN_REL = 0.5
SOFT_MIN_LEN = 0   # >0: outputs at least this long are verified by content (all reference words present, short numbers
                   #     ignored) instead of exact token match
SOFT_DENSE_FIRST = False  # long outputs: scan candidates dense -> sparse
UNIFORM = False    # True: every head of a layer keeps the same tokens, so decompress returns no mask at all
FALLBACK_PICK = "match"  # unverified samples: "match" (longest reproduced prefix) | "dense" (densest under cap)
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


class KVCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    def _words(self, ids):
        text = self.tok.decode([i for i in ids if i not in EOS], skip_special_tokens=True).lower()
        return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", text) if not (w.isdigit() and len(w) <= 3)}

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def _decode(self, layers, feed, start_pos, n_steps, record=None, ref=None, margins=None):
        """Greedy decode on top of per-layer prompt caches; returns the n_steps produced tokens.

        layers: list of (K [1,8,L,128] bf16, V, mask [1,8,L] or None). Feeds the token(s) `feed` (int or list,
        teacher-forced) from start_pos on, then the produced tokens. record(li, p[8,L]) gets per-kv-head attention (max over its query heads) to the prompt
        part. ref: stop at the first produced token that differs from ref.
        """
        mdl = self.model.model
        dev = layers[0][0].device
        feed = [int(feed)] if isinstance(feed, int) else [int(x) for x in feed]
        nf = len(feed) - 1          # forced steps whose output is not part of the answer
        n_steps = n_steps + nf      # buffer/loop length
        bufs = []
        for K, V, M in layers:
            L = K.shape[2]
            if M is not None and bool(M.all()):
                M = None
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
        tok = feed[0]
        for t in range(n_steps):
            if t < len(feed):
                tok = feed[t]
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
                        record(li, pr[:, :, :L].amax(1), q[0, :, 0])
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
                        record(li, lg.softmax(-1)[:, :, :L].amax(1), q[0, :, 0])
                    if mb is None:
                        o = F.scaled_dot_product_attention(q, Kc, Vc, scale=att.scaling, enable_gqa=True)
                    else:
                        o = F.scaled_dot_product_attention(q, Kc.repeat_interleave(GRP, 1), Vc.repeat_interleave(GRP, 1),
                                                           attn_mask=mb[:, :, :, :n], scale=att.scaling)
                o = o.transpose(1, 2).reshape(1, 1, N_Q * HD)
                h = res + att.o_proj(o)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            if t < nf:
                continue
            logits = self.model.lm_head(mdl.norm(h))[0, -1].float()
            tok = int(logits.argmax())
            t = t - nf
            if margins is not None:
                tgt = ref[t] if (ref is not None and t < len(ref)) else tok
                lt = logits[tgt].clone()
                logits[tgt] = float("-inf")
                margins.append(float(lt - logits.max()))
            out.append(tok)
            if ref is not None and (t >= len(ref) or tok != ref[t]):
                break
            if tok in EOS:
                break
        del bufs
        return out

    # ------------------------------------------------------------------ compress
    @torch.no_grad()
    def _compensation(self, kv, Qs, keep):
        """Per (layer, kv-head) synthetic token standing in for all dropped prompt tokens.

        v_c = attention-weighted mean of dropped values (as seen by the oracle queries),
        k_c = least-squares key so that q.k_c*scale ~= logsumexp(q.k_i*scale, dropped i) for the oracle queries.
        """
        ck = torch.zeros(N_LAYERS, N_KV, HD, device=keep.device)
        cv = torch.zeros(N_LAYERS, N_KV, HD, device=keep.device)
        for li in range(N_LAYERS):
            Q = torch.stack(Qs[li])  # [T, 32, 128]
            T = Q.shape[0]
            Qh = Q.view(T, N_KV, GRP, HD).permute(1, 0, 2, 3).reshape(N_KV, T * GRP, HD)
            scale = self.model.model.layers[li].self_attn.scaling
            K = kv[li][0][0].float()
            V = kv[li][1][0].float()
            lg = torch.einsum("hnd,hsd->hns", Qh, K) * scale
            drop = ~keep[li]
            lgD = lg.masked_fill(~drop[:, None, :], float("-inf"))
            lseD = torch.logsumexp(lgD, -1)
            lseA = torch.logsumexp(lg, -1)
            w = torch.exp(lseD - lseA).nan_to_num(0.0)  # dropped mass fraction per query
            pD = torch.softmax(lgD, -1).nan_to_num(0.0)
            oD = torch.einsum("hns,hsd->hnd", pD, V)
            ws = w.sum(1).clamp_min(1e-12)
            cv[li] = (w[..., None] * oD).sum(1) / ws[:, None]
            sw = w.sqrt()
            A = Qh * sw[..., None] * scale
            bb = (torch.where(torch.isfinite(lseD), lseD, torch.zeros_like(lseD)) * sw)
            AtA = A.transpose(1, 2) @ A
            lam = 1e-3 * AtA.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-6)
            AtA = AtA + lam[:, None, None] * torch.eye(HD, device=A.device)
            ck[li] = torch.linalg.solve(AtA, (A.transpose(1, 2) @ bb[..., None]))[..., 0]
            del lg, lgD, pD, oD, K, V
        return ck, cv

    @torch.no_grad()
    def compress(self, kv, queries, info):
        t0 = time.time()
        S = kv[0][0].shape[2]
        dev = kv[0][0].device
        ids = info["input_ids"][0]
        if ids.shape[0] > S:
            # the cache does not cover the whole prompt: decoding will feed the remaining prompt tokens first
            first_tok = [int(x) for x in ids[S:]]
        else:
            # cache covers the prompt: first answer token = model prediction at the last prompt position
            first_tok = self._decode([(k[:, :, :S - 1], v[:, :, :S - 1], None) for k, v in kv], int(ids[min(S, ids.shape[0]) - 1]),
                                     S - 1, 1)[0]
        # B: oracle decode on the full cache, recording attention + queries
        smax = torch.zeros(N_LAYERS, N_KV, S, device=dev)
        Qs = [[] for _ in range(N_LAYERS)]

        def rec(li, p, q):
            torch.maximum(smax[li], p, out=smax[li])
            Qs[li].append(q.float())

        omarg = []
        oracle = [] if first_tok in EOS else self._decode([(k, v, None) for k, v in kv], first_tok, S, GEN_MAX,
                                                          record=rec, margins=omarg)
        t_oracle = time.time() - t0
        # C: candidates
        forced = torch.zeros(S, dtype=torch.bool, device=dev)
        forced[:N_SINK] = True
        forced[max(0, S - KEEP_LAST):] = True
        s = smax
        if POOL > 1:
            s = F.max_pool1d(s.view(-1, 1, S), POOL, stride=1, padding=POOL // 2).view(N_LAYERS, N_KV, S)
        s = s.masked_fill(forced, -1.0)
        top_min = torch.zeros(N_LAYERS, N_KV, S, dtype=torch.bool, device=dev)
        if MIN_KEEP > 0:
            top_min.scatter_(-1, s.topk(MIN_KEEP, dim=-1).indices, True)
        orig_bytes = N_LAYERS * 2 * N_KV * S * HD * 2
        cap = orig_bytes / CAP_RATIO if CAP_RATIO > 0 else float("inf")
        kcache = {}

        def keep_mask(thr):
            if thr not in kcache:
                k = (s >= thr) | top_min | forced
                if UNIFORM:  # same token set for all heads of a layer -> no padding, no mask needed
                    k = k.any(1, keepdim=True).expand(-1, N_KV, -1)
                kcache[thr] = k
            return kcache[thr]

        def est_bytes(thr, kb, vb, comp):
            return int(keep_mask(thr).sum()) * (_qbytes(kb) + _qbytes(vb)) + (N_LAYERS * N_KV * 2 * HD * 2 if comp else 0)

        ccache = {}

        def make(thr, kb, vb, comp):
            keep = keep_mask(thr)
            out = {"n": keep.sum(-1).to(torch.int16), "kb": kb, "vb": vb,
                   "k": _quant(torch.cat([kv[li][0][0][keep[li]] for li in range(N_LAYERS)]), kb),
                   "v": _quant(torch.cat([kv[li][1][0][keep[li]] for li in range(N_LAYERS)]), vb)}
            if comp and oracle:
                if thr not in ccache:
                    ccache[thr] = self._compensation(kv, Qs, keep)
                ck, cv = ccache[thr]
                out["ck"], out["cv"] = ck.to(torch.bfloat16), cv.to(torch.bfloat16)
            return out

        if not oracle:
            return make(0.01, 4, 4, False)
        ref = oracle
        soft = SOFT_MIN_LEN > 0 and len(ref) >= SOFT_MIN_LEN
        ref_words = self._words(ref) if soft else set()
        tested = {}
        try_t = [0.0]

        def ok(key):
            if key not in tested:
                t_start = time.time()
                try:
                    return _ok(key)
                finally:
                    try_t[0] = max(try_t[0], time.time() - t_start)
            return tested[key][0]

        def _ok(key):
            if key not in tested:
                c = make(*key)
                cm = []
                if soft:
                    got = self._decode(_unpack(c), first_tok, S, len(ref))
                    tested[key] = (ref_words <= self._words(got), c, len(self._words(got) & ref_words))
                    return tested[key][0]
                got = self._decode(_unpack(c), first_tok, S, len(ref), ref=ref, margins=cm)
                m = 0
                while m < min(len(got), len(ref)) and got[m] == ref[m]:
                    m += 1
                good = got == ref
                if good and MARGIN > 0:
                    good = all(c_ >= min(MARGIN, MARGIN_REL * o_) for c_, o_ in zip(cm, omarg))
                tested[key] = (good, c, m)
            return tested[key][0]

        def timeout():
            # predictive: do not start a try that would likely end past the budget
            return time.time() - t0 + try_t[0] > TIME_BUDGET

        best = None
        thrs = sorted(THRS, reverse=True)  # sparse -> dense
        if soft and SOFT_DENSE_FIRST:
            # long outputs rarely survive sparse sets: start at the densest candidate under the cap, then go sparser
            under = [t for t in reversed(thrs) if est_bytes(t, 4, 4, True) <= cap]
            for thr in under:
                if timeout():
                    break
                if ok((thr, 4, 4, True)):
                    best = (thr, 4, 4, True)
                else:
                    break
            thrs_loop = []
        else:
            thrs_loop = thrs
        for i, thr in enumerate(thrs_loop):
            if timeout():
                break
            for comp in COMP_ORDER:
                key = (thr, 4, 4, comp)
                if est_bytes(*key) <= cap and ok(key):
                    best = key
                    break
            if best is not None:
                break
        if best is not None:
            j = thrs.index(best[0])
            tries = []
            for jj in range(j, min(j + 1 + CHEAP_DENSER, len(thrs))):
                for kb, vb in CHEAP_BITS:
                    key = (thrs[jj], kb, vb, best[3])
                    tries.append((est_bytes(*key), key))
            for nb, key in sorted(tries):
                if timeout() or nb >= est_bytes(*best):
                    break
                if ok(key):
                    best = key
                    break
        verified = best is not None
        if best is None:
            if CAP_RATIO <= 0:
                best = (min(THRS), 16, 16, True)
            elif FALLBACK_PICK == "match" and tested:
                # best effort: the tried candidate (under the cap) that reproduced the longest prefix; ties -> denser
                best = max(tested, key=lambda k: (tested[k][2], est_bytes(*k)))
            else:
                fitting = [(est_bytes(t, 4, 4, True), (t, 4, 4, True)) for t in thrs if est_bytes(t, 4, 4, True) <= cap]
                best = max(fitting)[1] if fitting else (thrs[0], 2, 2, True)
        self.last_stats = dict(t_oracle=round(t_oracle, 2), t_total=round(time.time() - t0, 2), n_oracle=len(oracle),
                               choice=list(best), verified=verified, n_tries=len(tested), est_bytes=est_bytes(*best),
                               match=tested[best][2] if best in tested else None, soft=soft)
        return tested[best][1] if best in tested else make(*best)

    # ------------------------------------------------------------------ decompress
    @torch.no_grad()
    def decompress(self, c):
        # omit the mask where every head sees every position (always the case with UNIFORM)
        return [(K, V) if bool(M.all()) else (K, V, M) for K, V, M in _unpack(c)]

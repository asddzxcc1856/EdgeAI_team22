"""SnapQuant: question-aware token selection (SnapKV/Ada-KV style) + low-bit packed quantization.

compress():
  * score every prompt token per (layer, kv-head) with attention from the last W query tokens
    (GQA: 4 query heads per kv head, aggregated), max-pooled so multi-token spans (digits!) survive
  * always keep a few attention-sink tokens and the last `KEEP_LAST` tokens (question + chat template)
  * per-layer budget = KEEP_FRAC * S head-tokens * 8 heads, distributed across heads by top-k (Ada-KV)
  * kept K/V vectors quantized per token-head with asymmetric min/max (BITS bits), bit-packed into uint8
decompress():
  * unpack/dequantize, scatter per head into a padded [1,8,L,128] tensor + bool mask
No positions are stored: keys already carry RoPE, and order inside the cache is irrelevant to attention.
"""
import math

import torch
import torch.nn.functional as F

# ---- config (sweeps rewrite these lines) ----
KEEP_FRAC = 0.05      # fraction of (token, head) pairs kept per layer, before the always-kept tokens
MIN_KEEP = 64         # minimum head-tokens per head (besides forced)
KEEP_LAST = 32        # last tokens always kept (question tail + template)
N_SINK = 4            # first tokens always kept
POOL = 7              # max-pool kernel over token scores
K_BITS = 4
V_BITS = 4
GROUP = 128           # quantization group size along head_dim
WINDOW = 64           # query_window
AGG = "max"           # aggregate GQA query heads: max | mean
HADAMARD = False      # rotate vectors by an orthonormal Hadamard matrix before quantization
# ---------------------------------------------

N_LAYERS, N_KV, HD = 36, 8, 128


def _hadamard(n, device):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


_H = {}


def _rot(x, inverse=False):
    if not HADAMARD:
        return x
    dev = x.device
    if dev not in _H:
        _H[dev] = _hadamard(HD, dev)
    h = _H[dev]
    return x.float() @ (h.T if inverse else h)


def _quant(x, bits, group):
    """x [N, 128] float -> (packed uint8 [N, 128*bits/8], mn fp16 [N, G], scale fp16 [N, G])."""
    if bits >= 16:
        return (x.to(torch.bfloat16),)
    n = x.shape[0]
    xg = x.float().view(n, HD // group, group)
    mn = xg.amin(-1, keepdim=True)
    mx = xg.amax(-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    mn16, sc16 = mn.half(), scale.half()
    q = torch.round((xg - mn16.float()) / sc16.float()).clamp_(0, qmax).to(torch.uint8).view(n, HD)
    per = 8 // bits
    q = q.view(n, HD // per, per)
    packed = torch.zeros(n, HD // per, dtype=torch.uint8, device=x.device)
    for i in range(per):
        packed |= q[:, :, i] << (i * bits)
    return packed, mn16.view(n, -1), sc16.view(n, -1)


def _dequant(t, bits, group):
    if bits >= 16:
        return t[0].float()
    packed, mn, sc = t
    n = packed.shape[0]
    per = 8 // bits
    mask = (1 << bits) - 1
    q = torch.stack([(packed >> (i * bits)) & mask for i in range(per)], dim=-1).view(n, HD).float()
    q = q.view(n, HD // group, group)
    return (q * sc.float().unsqueeze(-1) + mn.float().unsqueeze(-1)).view(n, HD)


class KVCompressor:
    query_window = WINDOW

    def __init__(self, model, tokenizer):
        pass

    @torch.no_grad()
    def _scores(self, k, q):
        # k [8,S,128], q [32,W,128] -> scores [8,S]
        S, W = k.shape[1], q.shape[1]
        g = q.shape[0] // N_KV
        qg = q.view(N_KV, g, W, HD).float()
        logits = torch.einsum("hgwd,hsd->hgws", qg, k.float()) / math.sqrt(HD)
        # causal: window query j (position S-W+j) cannot see keys after it
        pos_q = torch.arange(S - W, S, device=k.device)
        pos_k = torch.arange(S, device=k.device)
        logits.masked_fill_((pos_k[None, :] > pos_q[:, None])[None, None], float("-inf"))
        p = logits.softmax(-1).mean(2)  # [8, g, S]
        s = p.amax(1) if AGG == "max" else p.mean(1)
        if POOL > 1:
            s = F.max_pool1d(s[:, None], POOL, stride=1, padding=POOL // 2)[:, 0]
        return s

    @torch.no_grad()
    def compress(self, kv, queries, info):
        out = {"S": kv[0][0].shape[2], "layers": []}
        for li, ((k, v), q) in enumerate(zip(kv, queries)):
            k, v, q = k[0], v[0], q[0]
            S = k.shape[1]
            s = self._scores(k, q)
            forced = torch.zeros(S, dtype=torch.bool, device=k.device)
            forced[:N_SINK] = True
            forced[max(0, S - KEEP_LAST):] = True
            s = s.masked_fill(forced[None], float("inf"))
            n_forced = int(forced.sum())
            budget = int(KEEP_FRAC * S * N_KV)
            # ensure per-head minimum by boosting each head's top-MIN_KEEP
            if MIN_KEEP > 0:
                mk = min(MIN_KEEP + n_forced, S)
                top_idx = s.topk(mk, dim=-1).indices
                s = s.scatter(1, top_idx, float("inf"))
                budget = max(budget, mk * N_KV)
            budget = min(budget + n_forced * N_KV, S * N_KV)
            flat = s.reshape(-1)
            sel = flat.topk(budget).indices
            keep = torch.zeros(N_KV * S, dtype=torch.bool, device=k.device)
            keep[sel] = True
            keep = keep.view(N_KV, S)
            counts = keep.sum(1)
            kk = k[keep]  # [N,128] (head-major order)
            vv = v[keep]
            out["layers"].append({
                "n": counts.to(torch.int16),
                "k": _quant(_rot(kk), K_BITS, GROUP),
                "v": _quant(_rot(vv), V_BITS, GROUP),
            })
        return out

    @torch.no_grad()
    def decompress(self, c):
        res = []
        for lay in c["layers"]:
            counts = lay["n"].long()
            kk = _rot(_dequant(lay["k"], K_BITS, GROUP), inverse=True)
            vv = _rot(_dequant(lay["v"], V_BITS, GROUP), inverse=True)
            L = int(counts.max())
            dev = kk.device
            pos = torch.arange(L, device=dev)[None].expand(N_KV, L)
            mask = pos < counts[:, None]
            K = torch.zeros(N_KV, L, HD, device=dev)
            V = torch.zeros(N_KV, L, HD, device=dev)
            K[mask] = kk
            V[mask] = vv
            res.append((K[None].to(torch.bfloat16), V[None].to(torch.bfloat16), mask[None]))
        return res

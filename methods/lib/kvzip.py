"""KVzip-style scoring (Kim et al. 2025; re-implemented from the description / official repo idea).
Context-reconstruction importance: after the normal prefill, feed "repeat the previous context" + the context again on top of
the original cache; score of a cached KV pair = max over the repeat queries (and over the heads of its GQA group) of the
attention probability it receives. Needs the model (given to __init__) and the token ids, which compress() does not receive ->
recovered from layer-0 hidden states by nearest-neighbour over RMSNorm(embedding) (observe_prefill layer 0)."""
import math

import torch

PROMPT = "\n\nRepeat the previous context exactly:\n"


def _rot(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


@torch.no_grad()
def recover_ids(model, h0):
    """h0 [1,T,H] = input_layernorm(embed(ids)) -> ids [T] by max cosine over the vocabulary."""
    emb = model.model.embed_tokens.weight
    ln = model.model.layers[0].input_layernorm
    h = h0[0].to(emb.device).float()
    hn = torch.nn.functional.normalize(h, dim=-1)
    best = torch.full((h.shape[0],), -2.0, device=h.device)
    ids = torch.zeros(h.shape[0], dtype=torch.long, device=h.device)
    for s in range(0, emb.shape[0], 8192):
        e = ln(emb[s:s + 8192])
        sim = hn @ torch.nn.functional.normalize(e.float(), dim=-1).t()
        m, a_ = sim.max(dim=1)
        upd = m > best
        best = torch.where(upd, m, best)
        ids = torch.where(upd, a_ + s, ids)
    return ids, float(best.min())


@torch.no_grad()
def kvzip_scores(model, tok, ids, kv, chunk=128):
    """-> {layer: [Hkv, T] scores}. Hand-written layer loop over the model's own modules (no HF cache / symbols needed):
    x = embeddings of [prompt + ids]; at each layer K/V = [original cached K/V ; new K/V], causal attention for the new tokens,
    score = max attention prob. that the repeat-queries put on the T original keys (max over queries and GQA group)."""
    inner = model.model
    dev = inner.embed_tokens.weight.device
    T = ids.shape[0]
    pre = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
    new = torch.cat([pre, ids.to(dev)]).unsqueeze(0)
    n, npre = new.shape[1], pre.shape[0]
    x = inner.embed_tokens(new)
    pos = torch.arange(T, T + n, device=dev).unsqueeze(0)
    cos, sin = inner.rotary_emb(x, pos)                                   # [1, n, D]
    cos, sin = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    scores = {}
    for i, layer in enumerate(inner.layers):
        at = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (1, n, -1, at.head_dim)
        q = at.q_norm(at.q_proj(h).view(shape)).transpose(1, 2).float()
        k = at.k_norm(at.k_proj(h).view(shape)).transpose(1, 2).float()
        v = at.v_proj(h).view(shape).transpose(1, 2).float()
        q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
        Hkv = k.shape[1]
        g = q.shape[1] // Hkv
        K = torch.cat([kv[i][0].to(dev).float(), k], dim=2).repeat_interleave(g, dim=1)
        V = torch.cat([kv[i][1].to(dev).float(), v], dim=2).repeat_interleave(g, dim=1)
        ar = torch.arange(T + n, device=dev)
        best = torch.zeros(q.shape[1], T, device=dev)
        outs = []
        for s0 in range(0, n, chunk):
            e = min(n, s0 + chunk)
            lg = (q[:, :, s0:e] @ K.transpose(-1, -2)) / math.sqrt(q.shape[-1])
            lg = lg.masked_fill(ar.view(1, -1) > (T + torch.arange(s0, e, device=dev)).view(-1, 1), float("-inf"))
            p = torch.softmax(lg, dim=-1)
            outs.append(p @ V)
            if e > npre:
                best = torch.maximum(best, p[0][:, max(0, npre - s0):, :T].amax(dim=1))
        o = torch.cat(outs, dim=2).transpose(1, 2).reshape(1, n, -1).to(x.dtype)
        x = x + at.o_proj(o)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        scores[i] = best.view(Hkv, g, T).amax(dim=1).cpu()
    return scores

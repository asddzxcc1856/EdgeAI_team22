"""KVzip-style scoring (Kim et al. 2025; re-implemented from the description / official repo idea).
Context-reconstruction importance: after the normal prefill, feed "repeat the previous context" + the context again on top of
the original cache; score of a cached KV pair = max over the repeat queries (and over the heads of its GQA group) of the
attention probability it receives. Needs the model (given to __init__) and the token ids, which compress() does not receive ->
recovered from layer-0 hidden states by nearest-neighbour over RMSNorm(embedding) (observe_prefill layer 0)."""
import math

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

PROMPT = "\n\nRepeat the previous context exactly:\n"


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
def kvzip_scores(model, tok, ids, kv, chunk=64, piece=1024):
    """-> {layer: [Hkv, T] scores}. kv = original [(k,v)] on any device (ids[:-1] convention: len(ids)==T)."""
    dev = model.model.embed_tokens.weight.device
    T = ids.shape[0]
    pre = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
    new = torch.cat([pre, ids.to(dev)]).unsqueeze(0)
    cache = DynamicCache()
    for l, (k, v) in enumerate(kv):
        cache.update(k.to(dev), v.to(dev), l)
    torch.cuda.empty_cache()
    scores, hooks = {}, []

    def make(i):
        def hook(attn, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            shape = (*h.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            kn = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            q, kn = apply_rotary_pos_emb(q, kn, cos, sin)
            Kc = cache.layers[i].keys                              # original T keys + earlier repeat chunks
            tot, n = Kc.shape[2], h.shape[1]
            Hkv, g = Kc.shape[1], q.shape[1] // Kc.shape[1]
            Kall = torch.cat([Kc, kn], dim=2).float().repeat_interleave(g, dim=1)
            ar = torch.arange(tot + n, device=q.device)
            best = scores.get(i)
            best = torch.zeros(q.shape[1], T, device=q.device) if best is None else best.to(q.device).repeat_interleave(g, dim=0)
            skip = max(0, len(pre) - (tot - T))                    # prompt queries are not scored
            for s in range(skip, n, chunk):
                e = min(n, s + chunk)
                lg = (q[:, :, s:e].float() @ Kall.transpose(-1, -2)) / math.sqrt(q.shape[-1])
                lg = lg.masked_fill(ar.view(1, -1) > (tot + torch.arange(s, e, device=q.device)).view(-1, 1), float("-inf"))
                p = torch.softmax(lg, dim=-1)[0][:, :, :T]
                best = torch.maximum(best, p.amax(dim=1))
            scores[i] = best.view(Hkv, g, T).amax(dim=1).cpu()      # stored per KV head (max over the group)
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make(i), with_kwargs=True))
    try:
        for s in range(0, new.shape[1], piece):                    # chunked prefill of the repeat pass (memory)
            model(input_ids=new[:, s:s + piece], past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return scores

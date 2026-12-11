"""Real Qwen3-8B KV collection + generation from a (possibly reconstructed) KV cache.

Convention (fixed for all methods): the KV covers prompt tokens [0, T-1) -- i.e. a prefill of
input_ids[:-1]. The last prompt token is fed at generation time, so the first generated token
comes from (cache + last token). Chat template is applied with thinking disabled.
Queries: post-q_norm, post-RoPE queries of the last `query_len` prefill tokens,
shape [1, num_q_heads, query_len, head_dim] per layer (same position space as the cached keys).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

MODEL_ID = "Qwen/Qwen3-8B"


def load_model(model_id=MODEL_ID, max_gpu_gib: float | None = None, device="cuda"):
    """BF16. If the GPU is shared/too small, pass max_gpu_gib to offload remaining layers to CPU
    (exact numerics, slower; no quantisation)."""
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = {"dtype": torch.bfloat16}
    if max_gpu_gib is not None:
        kw.update(device_map="auto", max_memory={0: f"{max_gpu_gib}GiB", "cpu": "48GiB"})
    else:
        kw.update(device_map=device)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    return model, tok


def build_input_ids(tok, user_prompt: str, system: str | None = None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


class _QueryCapture:
    def __init__(self, model, query_len):
        self.q, self.hooks, self.query_len = {}, [], query_len
        for i, layer in enumerate(model.model.layers):
            self.hooks.append(layer.self_attn.register_forward_pre_hook(self._make(i), with_kwargs=True))

    def _make(self, i):
        def hook(attn, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            n = self.query_len
            h = h[:, -n:]
            shape = (*h.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            q, _ = apply_rotary_pos_emb(q, q, cos[:, -n:], sin[:, -n:])
            self.q[i] = q.detach().cpu()
        return hook

    def close(self):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def collect_kv(model, input_ids: torch.Tensor, query_len: int = 64):
    """-> dict(kv=[(k,v)...] on CPU, queries=[...], input_ids, info). KV from prefill of ids[:-1]."""
    ids = input_ids.to(model.device if hasattr(model, "device") else "cuda")
    pre = ids[:, :-1]
    qn = min(query_len, pre.shape[1])
    cap = _QueryCapture(model, qn)
    try:
        cache = DynamicCache()
        model(input_ids=pre, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        cap.close()
    kv = [(l.keys.detach().cpu(), l.values.detach().cpu()) for l in cache.layers]
    queries = [cap.q[i] for i in range(len(kv))]
    cfg = model.config
    info = {"seq_len": pre.shape[1], "query_len": qn, "num_layers": len(kv),
            "num_kv_heads": cfg.num_key_value_heads, "num_q_heads": cfg.num_attention_heads,
            "head_dim": cfg.head_dim, "model": getattr(cfg, "_name_or_path", MODEL_ID)}
    return {"kv": kv, "queries": queries, "input_ids": input_ids.cpu(), "info": info}


@torch.no_grad()
def generate_from_kv(model, tok, input_ids, kv, max_new_tokens=64):
    """Greedy decode continuing from `kv` (covering ids[:-1]). -> dict(text, token_ids, first_logits)."""
    dev = model.device
    cache = DynamicCache(ddp_cache_data=[(k.to(dev), v.to(dev)) for k, v in kv])
    ids = input_ids.to(dev)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache,
                         max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         top_k=None, output_scores=True, return_dict_in_generate=True)
    new = out.sequences[0, ids.shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True), "token_ids": new.cpu().tolist(),
            "first_logits": out.scores[0][0].float().cpu()}


# ---- generation from a compressed cache with per-layer lengths / per-head masks (competition spec) ----
_MASKS = {"m": None}


def _register_masked_attention():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask
    if "kvmask" in AttentionInterface._global_mapping:
        return

    def fn(module, query, key, value, attention_mask, **kw):
        m = _MASKS["m"][module.layer_idx]                       # bool [1, Hkv, L] or None
        Lk = key.shape[2]
        full = torch.ones(1, key.shape[1], Lk, dtype=torch.bool, device=key.device)
        if m is not None:
            full[:, :, :m.shape[2]] = m.to(key.device)           # newly appended tokens stay visible
        g = query.shape[1] // key.shape[1]
        full = full.repeat_interleave(g, dim=1)[:, :, None, :]   # [1, Hq, 1, Lk]
        kw.pop("is_causal", None)
        return sdpa_attention_forward(module, query, key, value, full, is_causal=False, **kw)

    AttentionInterface.register("kvmask", fn)
    AttentionMaskInterface.register("kvmask", sdpa_mask)


@torch.no_grad()
def generate_from_compressed(model, tok, input_ids, out, max_new_tokens=64):
    """Greedy decode from decompress() output: list of (k, v) or (k, v, mask); per-layer L may differ.
    New tokens get original-position RoPE (continue from len(ids)-1) and are visible to all heads."""
    _register_masked_attention()
    dev = model.device
    T = input_ids.shape[1]
    cache = DynamicCache(ddp_cache_data=[(e[0].to(dev), e[1].to(dev)) for e in out])
    _MASKS["m"] = [(e[2] if len(e) > 2 else None) for e in out]
    old = model.config._attn_implementation
    model.set_attn_implementation("kvmask")
    try:
        e = model.generation_config.eos_token_id
        eos = set(e if isinstance(e, list) else [e if e is not None else tok.eos_token_id])
        cur, pos, toks, first = input_ids[:, -1:].to(dev), T - 1, [], None
        for i in range(max_new_tokens):
            o = model(input_ids=cur, past_key_values=cache, use_cache=True,
                      position_ids=torch.tensor([[pos]], device=dev), cache_position=torch.tensor([pos], device=dev))
            lg = o.logits[0, -1].float()
            if first is None:
                first = lg.cpu()
            nxt = int(lg.argmax())
            toks.append(nxt)
            if nxt in eos:
                break
            cur, pos = torch.tensor([[nxt]], device=dev), pos + 1
    finally:
        model.set_attn_implementation(old)
        _MASKS["m"] = None
    return {"text": tok.decode(toks, skip_special_tokens=True), "token_ids": toks, "first_logits": first}


@torch.no_grad()
def run_observed_prefill(model, input_ids, comp):
    """Competition `observe_prefill` emulation: re-run the prefill of ids[:-1] and call
    comp.observe_prefill(layer_idx, hidden_states, queries, keys, values) after each layer's projections
    (hidden_states = attention input after input_layernorm; q/k post-norm post-RoPE; copies on the model device)."""
    ids = input_ids.to(model.device)[:, :-1]
    hooks = []

    def make(i):
        def hook(attn, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            shape = (*h.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            v = attn.v_proj(h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            comp.observe_prefill(i, h.clone(), q.clone(), k.clone(), v.clone())
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make(i), with_kwargs=True))
    try:
        model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()

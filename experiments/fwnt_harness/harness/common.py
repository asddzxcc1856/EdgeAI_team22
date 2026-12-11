"""Local emulation of the hackathon evaluator (not part of the submission).

The official harness is not public. This file reproduces what hack.pdf describes:
bf16 Qwen3 prefill -> KVCompressor.compress() -> torch.save size; then, in a fresh process,
KVCompressor.decompress() with the model unusable -> greedy decode -> case-insensitive
string match. The decode convention for the first answer token is unknown, so three are
supported (see Decoder.run):
  C  : first token taken from the full-prefill logits, then fed at position S.
  A1 : last prompt token re-fed at position S with the compressed cache.
  A2 : last prompt token re-fed at position S-1 with the compressed cache.
"""

import ast
import importlib.util
import json
import sys
import time

import torch
import torch.nn.functional as F

EVAL_PACKAGES = {"torch", "triton", "transformers", "tokenizers", "safetensors",
                 "accelerate", "huggingface_hub", "numpy"}


# ---------------------------------------------------------------------------- loading
def load_model(name, gpu_mem_gib=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    if gpu_mem_gib:
        kw.update(device_map="auto", max_memory={0: f"{gpu_mem_gib}GiB", "cpu": "60GiB"})
    else:
        kw.update(device_map="cuda")
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return model, tok


def load_submission(path):
    spec = importlib.util.spec_from_file_location("submission_compress", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_input_ids(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


def eos_ids(model, tok):
    ids = set()
    e = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(e, int):
        ids.add(e)
    elif e:
        ids.update(e)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


def score(pred, answers, metric):
    p = pred.lower()
    hits = [a.lower() in p for a in answers]
    if not hits:
        return 0.0
    return sum(hits) / len(hits) if metric == "all" else float(any(hits))


def kv_bytes(kv):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)


# ---------------------------------------------------------------------------- rule checks
def check_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    allowed = set(sys.stdlib_module_names) | EVAL_PACKAGES
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.split(".")[0] not in allowed]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                bad.append("relative import")
            elif node.module.split(".")[0] not in allowed:
                bad.append(node.module)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in ("__import__", "import_module"):
                bad.append(f"dynamic import ({name})")
    return bad


def hook_snapshot(model):
    import torch.nn.modules.module as mm
    n = 0
    for m in model.modules():
        n += len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        n += len(getattr(m, "_backward_pre_hooks", {}))
    for g in ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks",
              "_global_backward_pre_hooks"):
        n += len(getattr(mm, g, {}))
    return n


def weight_refs(obj, model):
    ptrs = {p.data_ptr() for p in model.parameters() if p.device.type != "meta"}
    found, seen = [], set()

    def walk(x, path, depth):
        if id(x) in seen or depth > 4:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if x.data_ptr() in ptrs:
                found.append(path)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}[{k!r}]", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]", depth + 1)

    for k, v in vars(obj).items():
        if k != "model" and not isinstance(v, torch.nn.Module):
            walk(v, k, 0)
    return found


class ModelTrap:
    """Raise if any nn.Module is called (emulates weights being cleared during decompress)."""

    def __enter__(self):
        def hook(mod, args):
            raise RuntimeError(f"model module {type(mod).__name__} called inside decompress()")
        self.h = torch.nn.modules.module.register_module_forward_pre_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


# ---------------------------------------------------------------------------- prefill
def _rope(x, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin


def _cache_list(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


@torch.no_grad()
def prefill(model, input_ids, comp):
    """Returns kv list, post-RoPE queries of the last W tokens, first greedy token, timings."""
    cfg = model.config
    Hq, D = cfg.num_attention_heads, cfg.head_dim
    dev = next(p for p in model.parameters() if p.device.type == "cuda").device
    ids = input_ids.to(dev)
    S = ids.shape[1]
    W = getattr(comp, "query_window", 64)
    W = S if W <= 0 else min(W, S)
    m = model.model
    pre_q = [None] * cfg.num_hidden_layers
    observe = getattr(comp, "observe_prefill", None)
    store = {}
    handles = []
    for li, layer in enumerate(m.layers):
        at = layer.self_attn

        def qhook(mod, inp, out, li=li):
            pre_q[li] = out[:, -W:].detach().clone()
            if observe:
                store[(li, "q")] = out.detach()
        handles.append(at.q_norm.register_forward_hook(qhook))
        if observe:
            def hhook(mod, inp, out, li=li):
                store[(li, "h")] = out.detach()

            def khook(mod, inp, out, li=li):
                store[(li, "k")] = out.detach()

            def vhook(mod, inp, out, li=li):
                store[(li, "v")] = out.detach()
            handles.append(layer.input_layernorm.register_forward_hook(hhook))
            handles.append(at.k_norm.register_forward_hook(khook))
            handles.append(at.v_proj.register_forward_hook(vhook))

            def ohook(mod, inp, out, li=li):  # after attention of this layer
                h = store.pop((li, "h"))
                q = store.pop((li, "q"))
                k = store.pop((li, "k"))
                v = store.pop((li, "v"))
                pos = torch.arange(S, device=h.device).view(1, -1)
                cos, sin = m.rotary_emb(h, pos)
                qr = _rope(q.transpose(1, 2), cos, sin)
                kr = _rope(k.transpose(1, 2), cos, sin)
                vr = v.view(1, S, -1, D).transpose(1, 2)
                observe(li, h.clone(), qr.clone(), kr.clone(), vr.clone())
            handles.append(at.o_proj.register_forward_hook(ohook))
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        out = m(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()
        t_prefill = time.time() - t0
    finally:
        for h in handles:
            h.remove()
    kv = _cache_list(out.past_key_values)
    pos = torch.arange(S - W, S, device=dev).view(1, -1)
    cos, sin = m.rotary_emb(pre_q[0], pos)
    queries = [_rope(q.transpose(1, 2), cos, sin).contiguous() for q in pre_q]
    logits = model.lm_head(out.last_hidden_state[:, -1:])
    first = int(logits[0, -1].float().argmax())
    return kv, queries, first, t_prefill


# ---------------------------------------------------------------------------- decode
class Decoder:
    """Greedy decode with a (possibly compressed) cache. Written independently of compress.py:
    HF-style repeat_kv + SDPA (bf16) or eager attention with fp32 softmax."""

    def __init__(self, model, attn="sdpa"):
        self.model = model
        cfg = model.config
        self.Hq, self.Hkv, self.D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.attn = attn

    @torch.no_grad()
    def run(self, layers, input_ids, S, mode, first_token, max_new, eos):
        dev = layers[0][0].device
        cache = []
        for item in layers:
            k, v = item[0].to(dev, torch.bfloat16), item[1].to(dev, torch.bfloat16)
            m = item[2].to(dev, torch.bool) if len(item) == 3 and item[2] is not None else None
            cache.append([k, v, m])
        ids = input_ids.view(-1)
        if mode == "C":
            out, feed, pos = [first_token], first_token, S
        elif mode == "A1":
            out, feed, pos = [], int(ids[-1]), S
        elif mode == "A2":
            out, feed, pos = [], int(ids[-1]), S - 1
        else:
            raise ValueError(mode)
        while len(out) < max_new and not (out and out[-1] in eos):
            logits = self._step(cache, feed, pos, dev)
            t = int(logits.argmax())
            out.append(t)
            feed, pos = t, pos + 1
        return out

    def _step(self, cache, tok, pos, dev):
        m = self.model.model
        x = m.embed_tokens(torch.tensor([[tok]], device=dev))
        cos, sin = m.rotary_emb(x, torch.tensor([[pos]], device=dev))
        G = self.Hq // self.Hkv
        for li, layer in enumerate(m.layers):
            a = layer.input_layernorm(x)
            at = layer.self_attn
            q = at.q_norm(at.q_proj(a).view(1, 1, self.Hq, self.D)).transpose(1, 2)
            k = at.k_norm(at.k_proj(a).view(1, 1, self.Hkv, self.D)).transpose(1, 2)
            v = at.v_proj(a).view(1, 1, self.Hkv, self.D).transpose(1, 2)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            ck, cv, cm = cache[li]
            ck = torch.cat([ck, k], 2)
            cv = torch.cat([cv, v], 2)
            if cm is not None:
                cm = torch.cat([cm, torch.ones(1, self.Hkv, 1, dtype=torch.bool, device=dev)], 2)
            cache[li] = [ck, cv, cm]
            K = ck.repeat_interleave(G, dim=1)
            V = cv.repeat_interleave(G, dim=1)
            mask = cm.repeat_interleave(G, dim=1)[:, :, None, :] if cm is not None else None
            if self.attn == "sdpa":
                o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=self.D ** -0.5)
            else:
                w = torch.matmul(q, K.transpose(2, 3)) * self.D ** -0.5
                if mask is not None:
                    w = w.masked_fill(~mask, float("-inf"))
                w = torch.softmax(w.float(), dim=-1).to(q.dtype)
                o = torch.matmul(w, V)
            o = o.transpose(1, 2).reshape(1, 1, self.Hq * self.D)
            x = x + at.o_proj(o)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(m.norm(x))[0, -1].float()


def validate_layers(layers, n_layers, Hkv, D, S):
    assert isinstance(layers, list) and len(layers) == n_layers, "decompress must return a list per layer"
    for li, item in enumerate(layers):
        assert len(item) in (2, 3), f"layer {li}: tuple of 2 or 3"
        k, v = item[0], item[1]
        assert k.shape == v.shape and k.dim() == 4 and k.shape[0] == 1 and k.shape[1] == Hkv and k.shape[3] == D, \
            f"layer {li}: bad shape {tuple(k.shape)}"
        assert 1 <= k.shape[2] <= S, f"layer {li}: L={k.shape[2]} outside [1, {S}]"
        if len(item) == 3 and item[2] is not None:
            assert item[2].dtype == torch.bool and tuple(item[2].shape) == (1, Hkv, k.shape[2]), f"layer {li}: bad mask"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

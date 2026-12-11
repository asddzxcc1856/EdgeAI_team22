"""Local re-implementation of the hackathon grading pipeline.

Per sample:  prefill (observe_prefill hooks, last-W queries) -> compress() -> torch.save -> bytes (size measured)
             -> torch.load -> decompress() on a *fresh* KVCompressor instance -> greedy decode -> score.

Decode convention (conservative): prompt[:-1] is prefilled/compressed; the last prompt token is fed first at
position n-1 on top of the decompressed cache, so even the first answer token depends on the compressed cache.
Use --first-token-from-prefill to emulate the alternative convention.

Usage: python harness/kvbench.py --method methods/foo/compress.py --data data/dev.jsonl --out results/foo_dev.jsonl
       (--method baseline runs the uncompressed reference and caches outputs in results/baseline_<data>.jsonl)
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_LAYERS, N_KV, HEAD_DIM = 36, 8, 128
EOS_IDS = {151645, 151643}

_ORIG_SDPA = getattr(ALL_ATTENTION_FUNCTIONS["sdpa"], "_orig", ALL_ATTENTION_FUNCTIONS["sdpa"])
STATE = {"mode": None}
MASK_MODE = ["interleave"]  # how decode expands the [1,8,L] mask to 32 query heads (grader-convention tests)


def _patched_attention(module, query, key, value, attention_mask, **kw):
    mode = STATE["mode"]
    li = module.layer_idx
    if mode == "prefill":
        if STATE.get("observe") is not None:
            STATE["observe"](li, STATE["hidden"].pop(li), query.clone(), key.clone(), value.clone())
        STATE["q_last"][li] = query[:, :, -STATE["W"]:].clone()
    elif mode == "decode":
        m = STATE["masks"][li]
        if m is not None:
            ltot, l = key.shape[2], m.shape[-1]
            full = torch.ones(1, N_KV, ltot, dtype=torch.bool, device=key.device)
            full[..., :l] = m
            groups = query.shape[1] // N_KV
            mm = STATE.get("mask_mode", "interleave")
            if mm == "ignore":
                full[:] = True
            exp = full.repeat(1, groups, 1) if mm == "tile" else full.repeat_interleave(groups, dim=1)
            attention_mask = exp[:, :, None, :].expand(-1, -1, query.shape[2], -1)
    return _ORIG_SDPA(module, query, key, value, attention_mask, **kw)


_patched_attention._orig = _ORIG_SDPA
ALL_ATTENTION_FUNCTIONS["sdpa"] = _patched_attention


def load_method(path):
    spec = importlib.util.spec_from_file_location(f"kvmethod_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.KVCompressor


class IdentityCompressor:
    query_window = 64

    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return [(k.clone(), v.clone()) for k, v in kv]

    def decompress(self, c):
        return c


def count_hooks(model):
    n = 0
    for m in model.modules():
        n += len(m._forward_hooks) + len(m._forward_pre_hooks) + len(getattr(m, "_forward_hooks_with_kwargs", {}))
    n += len(torch.nn.modules.module._global_forward_hooks) + len(torch.nn.modules.module._global_forward_pre_hooks)
    return n


@torch.no_grad()
def prefill(model, comp, input_ids):
    W = getattr(comp, "query_window", 64)
    S = input_ids.shape[1]
    W = S if (W is None or W <= 0) else min(W, S)
    observe = getattr(comp, "observe_prefill", None)
    STATE.update(mode="prefill", W=W, q_last={}, hidden={}, observe=observe)
    handles = []
    if observe is not None:
        for li, layer in enumerate(model.model.layers):
            def pre(mod, args, kwargs, li=li):
                STATE["hidden"][li] = kwargs["hidden_states"].clone()
            handles.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    cache = DynamicCache()
    try:
        model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
        STATE["mode"] = None
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(N_LAYERS)]
    queries = [STATE["q_last"][i] for i in range(N_LAYERS)]
    STATE["q_last"], STATE["hidden"] = {}, {}
    return kv, queries, W


def validate_decompressed(out, S):
    assert isinstance(out, (list, tuple)) and len(out) == N_LAYERS, "decompress must return 36 layers"
    keys, vals, masks = [], [], []
    for li, item in enumerate(out):
        k, v = item[0], item[1]
        m = item[2] if len(item) > 2 else None
        assert k.dim() == 4 and k.shape[0] == 1 and k.shape[1] == N_KV and k.shape[3] == HEAD_DIM, f"L{li} key {k.shape}"
        assert v.shape == k.shape, f"L{li} value {v.shape} vs {k.shape}"
        L = k.shape[2]
        assert 1 <= L <= S, f"L{li} length {L} not in [1,{S}]"
        if m is not None:
            assert m.dtype == torch.bool and tuple(m.shape) == (1, N_KV, L), f"L{li} mask {m.shape} {m.dtype}"
            m = m.to("cuda")
        keys.append(k.to("cuda", torch.bfloat16).contiguous())
        vals.append(v.to("cuda", torch.bfloat16).contiguous())
        masks.append(m)
    return keys, vals, masks


@torch.no_grad()
def greedy_decode(model, keys, vals, masks, first_token, start_pos, max_new_tokens):
    cache = DynamicCache()
    for li in range(N_LAYERS):
        cache.update(keys[li], vals[li], li)
    STATE.update(mode="decode", masks=masks, mask_mode=MASK_MODE[0])
    out = []
    feed = list(first_token) if isinstance(first_token, (list, tuple)) else [first_token]
    pos = start_pos
    try:
        for tk in feed[:-1]:  # teacher-forced prefix (e.g. the question in --qa-split mode), one token at a time
            model(input_ids=torch.tensor([[tk]], device="cuda"), past_key_values=cache, use_cache=True,
                  position_ids=torch.tensor([[pos]], device="cuda"), cache_position=torch.tensor([pos], device="cuda"))
            pos += 1
        tok = feed[-1]
        for _ in range(max_new_tokens):
            ids = torch.tensor([[tok]], device="cuda")
            logits = model(input_ids=ids, past_key_values=cache, use_cache=True,
                           position_ids=torch.tensor([[pos]], device="cuda"),
                           cache_position=torch.tensor([pos], device="cuda")).logits
            tok = int(logits[0, -1].argmax())
            if tok in EOS_IDS:
                break
            out.append(tok)
            pos += 1
    finally:
        STATE["mode"] = None
    return out


def score(pred, refs, metric):
    p = pred.lower()
    hits = [1.0 if r.lower() in p else 0.0 for r in refs]
    if not hits:
        return 0.0
    return sum(hits) / len(hits) if metric == "all" else max(hits)


def load_model(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    return model, tok


def run(args, model=None, tok=None):
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    MASK_MODE[0] = getattr(args, "mask_mode", "interleave")
    if model is None:
        model, tok = load_model(args.model)
    if args.method.startswith("script:"):
        # run an arbitrary script with the loaded model: --method script:path.py --script-args "a b"
        path = args.method[len("script:"):]
        g = {"__name__": "__job__", "__file__": os.path.abspath(path), "model": model, "tok": tok,
             "JOB_ARGV": [path] + (args.script_args.split() if args.script_args else [])}
        try:
            exec(compile(open(path).read(), path, "exec"), g)
        finally:
            g.clear()
            gc.collect()
            torch.cuda.empty_cache()
        return
    if args.method == "baseline":
        Comp = IdentityCompressor
    else:
        Comp = load_method(args.method)
    torch.manual_seed(0)
    t0 = time.time()
    comp_c = Comp(model, tok)  # "compression process" instance
    torch.manual_seed(0)
    comp_d = Comp(model, tok)  # "restore process" instance (never sees compress state)
    init_time = time.time() - t0
    assert count_hooks(model) == 0, "hooks left after __init__"

    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[: args.limit]
    if args.tasks:
        rows = [r for r in rows if any(t in r["task"] for t in args.tasks.split(","))]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids.split(","))]
    done = set()
    if os.path.exists(args.out) and not args.overwrite:
        done = {json.loads(l)["id"] for l in open(args.out)}
    fout = open(args.out, "a")
    tot_orig = tot_comp = 0
    for r in rows:
        if r["id"] in done:
            continue
        ids = tok(r["prompt_text"], return_tensors="pt")["input_ids"].to("cuda")
        q_ids = None
        if args.qa_split:
            # kvpress-style: compress only the context part; the question part is fed after decompress
            ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].to("cuda")
            q_ids = tok(r["prompt_text"][r["q_cut"]:], add_special_tokens=False)["input_ids"]
        n = ids.shape[1]
        if args.qa_split:
            pre_ids = ids
        elif args.first_token_from_prefill:
            pre_ids = ids
        else:
            pre_ids = ids[:, :-1]
        S = pre_ids.shape[1]
        torch.cuda.synchronize()
        ts = time.time()
        kv, queries, W = prefill(model, comp_c, pre_ids)
        info_ids = (ids if args.ids_full else pre_ids).clone()
        if args.qa_split and args.ids_with_q:
            # hypothesis: cache = context only, but info["input_ids"] = context + question (+ chat-template tail)
            info_ids = torch.cat([pre_ids, torch.tensor([q_ids], device=pre_ids.device)], 1)
        info = {"input_ids": info_ids, "context_length": S, "query_window": W}
        tc = time.time()
        compressed = comp_c.compress(kv, queries, info)
        assert count_hooks(model) == 0, "hooks left after compress"
        buf = io.BytesIO()
        torch.save(compressed, buf)
        nbytes = buf.tell()
        orig = N_LAYERS * 2 * N_KV * S * HEAD_DIM * 2
        del kv, queries, compressed
        torch.cuda.synchronize()
        t_comp = time.time() - tc
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)
        td = time.time()
        dec = comp_d.decompress(loaded)
        torch.cuda.synchronize()
        t_dec = time.time() - td
        keys, vals, masks = validate_decompressed(dec, S)
        del dec, loaded
        if args.qa_split:
            gen = greedy_decode(model, keys, vals, masks, q_ids, n, r["max_new_tokens"])
        elif args.first_token_from_prefill:
            # first token from uncompressed prefill logits (alternative convention)
            with torch.no_grad():
                lg = model(input_ids=ids, logits_to_keep=1).logits
            first = int(lg[0, -1].argmax())
            gen = [] if first in EOS_IDS else [first] + greedy_decode(model, keys, vals, masks, first, n, r["max_new_tokens"] - 1)
        else:
            gen = greedy_decode(model, keys, vals, masks, int(ids[0, -1]), n - 1, r["max_new_tokens"])
        torch.cuda.synchronize()
        total = time.time() - ts
        pred = tok.decode(gen, skip_special_tokens=True)
        s = score(pred, r["refs"], r["metric"])
        tot_orig += orig
        tot_comp += nbytes
        rec = dict(id=r["id"], task=r["task"], n_tokens=n, orig_bytes=orig, comp_bytes=nbytes, ratio=orig / nbytes,
                   score=s, pred=pred, refs=r["refs"], t_total=round(total, 2), t_compress=round(t_comp, 3),
                   t_decompress=round(t_dec, 3), kept=[k.shape[2] for k in keys],
                   stats=getattr(comp_c, "last_stats", None))
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"{r['id']:45s} n={n:6d} ratio={orig / nbytes:7.2f} score={s:.2f} t={total:5.1f}s | {pred[:60]!r}",
              flush=True)
        del keys, vals, masks
        torch.cuda.empty_cache()
    if tot_comp:
        print(f"RUN ratio={tot_orig / tot_comp:.2f} init={init_time:.1f}s")


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--script-args", default="")
    ap.add_argument("--data", default=f"{ROOT}/data/dev.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("QWEN_PATH", f"{ROOT}/models/Qwen3-8B"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--first-token-from-prefill", action="store_true")
    ap.add_argument("--qa-split", action="store_true",
                    help="compress the context only; feed the question after decompress (kvpress-style protocol)")
    ap.add_argument("--mask-mode", default="interleave", choices=["interleave", "tile", "ignore"])
    ap.add_argument("--ids-with-q", action="store_true",
                    help="with --qa-split: info['input_ids'] = context + question tokens (cache = context only)")
    ap.add_argument("--ids-full", action="store_true",
                    help="cache = prompt[:-1] but info['input_ids'] = full prompt (grader-convention hypothesis)")
    return ap


if __name__ == "__main__":
    run(make_parser().parse_args())

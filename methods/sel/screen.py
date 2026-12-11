"""Fast selection screening (no generation): for each hard sample, compute several question-agnostic selection
masks (bf16 KV, no quantization) and measure how well the masked cache reproduces the uncompressed model's own
answer: teacher-force question + baseline prediction (first NT tokens) and record mean NLL and argmax agreement.

Run through the worker queue:
  --method script:methods/sel/screen.py --script-args "data/hard.jsonl results/sel_screen.jsonl [limit]" --out /dev/null
(`model`, `tok`, `JOB_ARGV` are injected by harness/kvbench.py)
"""
import importlib.util
import json
import os
import time

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("selmod", os.path.join(ROOT, "methods/sel/compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

argv = JOB_ARGV[1:]  # noqa: F821
data_path = os.path.join(ROOT, argv[0])
out_path = os.path.join(ROOT, argv[1])
limit = int(argv[2]) if len(argv) > 2 else 0
shard = argv[3] if len(argv) > 3 else "0/1"   # "i/n": every n-th sample starting at i
NT = 48

V = [  # (name, cfg, keep)
    ("single_k16", {"SCORER": "single"}, 0.16),
    ("single_k10", {"SCORER": "single"}, 0.10),
    ("single_k25", {"SCORER": "single"}, 0.25),
    ("single_sm1", {"SCORER": "single", "SMOOTH_R": 1, "SMOOTH_A": 0.5}, 0.16),
    ("chunk_k16", {"SCORER": "chunk"}, 0.16),
    ("chunk_k10", {"SCORER": "chunk"}, 0.10),
    ("chunk_k25", {"SCORER": "chunk"}, 0.25),
    ("chunkg_k16", {"SCORER": "chunkg"}, 0.16),
    ("chunk_mean", {"SCORER": "chunk", "AGG": "mean"}, 0.16),
    ("chunk_mix", {"SCORER": "chunk", "AGG": "mix", "AGG_W": 1.0}, 0.16),
    ("chunk_sm1", {"SCORER": "chunk", "SMOOTH_R": 1, "SMOOTH_A": 0.5}, 0.16),
    ("chunk_sma2", {"SCORER": "chunk", "SMOOTH_R": 2, "SMOOTH_A": 1.0, "SMOOTH_MODE": "avg"}, 0.16),
    ("chunk_layer", {"SCORER": "chunk", "BUDGET": "layer"}, 0.16),
    ("chunk_head", {"SCORER": "chunk", "BUDGET": "head"}, 0.16),
    ("kv2_only", {"SCORER": "single", "KV2_ALPHA": 1.0}, 0.16),
    ("single_kv2a3", {"SCORER": "single", "KV2_ALPHA": 0.3}, 0.16),
    ("chunk_kv2a3", {"SCORER": "chunk", "KV2_ALPHA": 0.3}, 0.16),
    ("single_kv2a5", {"SCORER": "single", "KV2_ALPHA": 0.5}, 0.16),
    ("single_kv2a7", {"SCORER": "single", "KV2_ALPHA": 0.7}, 0.16),
    ("chunk_kv2a5", {"SCORER": "chunk", "KV2_ALPHA": 0.5}, 0.16),
    ("kv2_only_k10", {"SCORER": "single", "KV2_ALPHA": 1.0}, 0.10),
    ("single_kv2a5_k10", {"SCORER": "single", "KV2_ALPHA": 0.5}, 0.10),
    ("kv2_only_k25", {"SCORER": "single", "KV2_ALPHA": 1.0}, 0.25),
]
NEED = {"single", "chunk", "chunkg", "kv2"}

_prev = ALL_ATTENTION_FUNCTIONS["sdpa"]
CUR = {"masks": None}


def _attn(module, query, key, value, attention_mask, **kw):
    m = CUR["masks"]
    if m is not None:
        li = module.layer_idx
        S = m.shape[-1]
        ltot, q = key.shape[2], query.shape[2]
        full = torch.ones(query.shape[1], q, ltot, dtype=torch.bool, device=key.device)
        full[:, :, :S] = m[li].repeat_interleave(query.shape[1] // m.shape[1], 0)[:, None, :]
        full[:, :, S:] = torch.ones(q, ltot - S, dtype=torch.bool, device=key.device).tril(ltot - S - q)
        attention_mask = full[None]
    return _prev(module, query, key, value, attention_mask, **kw)


@torch.no_grad()
def evaluate(kv, keep, feed, nq, S):
    cache = DynamicCache()
    for li in range(M.N_LAYERS):
        cache.update(kv[li][0], kv[li][1], li)
    CUR["masks"] = keep
    try:
        L = len(feed)
        pos = torch.arange(S, S + L, device="cuda")
        lg = model(input_ids=torch.tensor([feed], device="cuda"), past_key_values=cache, use_cache=True,  # noqa: F821
                   position_ids=pos[None], cache_position=pos).logits[0].float()
    finally:
        CUR["masks"] = None
        del cache
    tgt = torch.tensor(feed[nq:], device="cuda")
    lp = torch.log_softmax(lg[nq - 1:L - 1], -1)
    nll = -lp.gather(1, tgt[:, None])[:, 0]
    agree = (lg[nq - 1:L - 1].argmax(-1) == tgt)
    first = int((~agree).nonzero()[0, 0]) if bool((~agree).any()) else len(tgt)
    return {"nll": float(nll.mean()), "nll_sum": float(nll.sum()), "agree": float(agree.float().mean()),
            "prefix": first / len(tgt), "n": len(tgt)}


def keep_mask(s, S, keep_frac):
    dev = s.device
    forced = torch.zeros(S, dtype=torch.bool, device=dev)
    forced[:M.N_SINK] = True
    forced[max(0, S - M.KEEP_LAST):] = True
    s = s.masked_fill(forced, float("inf"))
    nf = int(forced.sum())
    ktot = min(s.numel(), int(round(keep_frac * M.N_LAYERS * M.N_KV * (S - nf))) + nf * M.N_LAYERS * M.N_KV)
    th = s.flatten().topk(ktot).values[-1]
    return s >= th, nf


ALL_ATTENTION_FUNCTIONS["sdpa"] = _attn
try:
    comp = M.KVCompressor(model, tok)  # noqa: F821
    base = {}
    for l in open(os.path.join(ROOT, "results/hard_baseline.jsonl")):
        r = json.loads(l)
        base[r["id"]] = r
    rows = [json.loads(l) for l in open(data_path)]
    if limit:
        rows = rows[:limit]
    si, sn = (int(x) for x in shard.split("/"))
    rows = rows[si::sn]
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path)}
    fout = open(out_path, "a")
    for r in rows:
        if r["id"] in done or r["id"] not in base:
            continue
        ids_t = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].to("cuda")  # noqa: F821
        q_ids = tok(r["prompt_text"][r["q_cut"]:], add_special_tokens=False)["input_ids"]  # noqa: F821
        tgt = tok(base[r["id"]]["pred"], add_special_tokens=False)["input_ids"][:NT]  # noqa: F821
        if not tgt:
            continue
        S = ids_t.shape[1]
        cache = DynamicCache()
        with torch.no_grad():
            model(input_ids=ids_t, past_key_values=cache, use_cache=True, logits_to_keep=1)  # noqa: F821
        kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(M.N_LAYERS)]
        del cache
        ids = ids_t[0].tolist()
        start = 3 if ids and ids[0] == 151644 else 0
        t = {}
        raw = {}
        for key in ("single", "chunk", "kv2"):
            torch.cuda.synchronize()
            t0 = time.time()
            need = {key, "chunkg"} if key == "chunk" else {key}
            raw.update(comp.raw_scores(kv, ids, start, S, need))
            torch.cuda.synchronize()
            t[key] = round(time.time() - t0, 2)
        feed = q_ids + tgt
        res = {"id": r["id"], "task": r["task"], "S": S, "t": t, "base_score": base[r["id"]]["score"]}
        res["full"] = evaluate(kv, torch.ones(M.N_LAYERS, M.N_KV, S, dtype=torch.bool, device="cuda"), feed,
                               len(q_ids), S)
        for name, cfg, kf in V:
            nf = int(min(S, M.N_SINK) + min(S, M.KEEP_LAST))
            s = M.combine_scores(raw, cfg, S, kf, nf)
            keep, _ = keep_mask(s, S, kf)
            res[name] = evaluate(kv, keep, feed, len(q_ids), S)
            res[name]["kept"] = round(float(keep.float().mean()), 4)
        fout.write(json.dumps(res) + "\n")
        fout.flush()
        print(r["id"], S, t, {k: round(res[k]["nll"], 3) for k in ["full"] + [v[0] for v in V]}, flush=True)
        del kv, raw
        torch.cuda.empty_cache()
finally:
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _prev

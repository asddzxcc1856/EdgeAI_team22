"""Calibrate per-(layer, kv-head) retrieval importance (for per-head K bit allocation in methods/tc, HEAD_BITS).

Calibration rows are fresh RULER / LongBench samples NOT in data/{dev,test,dev_ap,test_ap,hard}.jsonl (as
calib_heads.py). For each row whose gold answer occurs verbatim in the context, teacher-force question + gold answer
on the full context cache and measure, per (layer, kv-head), the attention mass the group's queries put on the answer
span (mean over queries). r[l, h] = mean over rows. Saves methods/sel/rheads.pt {"r": [36, 8], "n": rows used}.

Job: --method script:methods/sel/calib_rheads.py --script-args "<per_ruler_task_len> <per_lb_task>" --out x
"""
import importlib.util
import json
import os
import random
import re
import sys
import time

import torch
from transformers.cache_utils import DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("selmod_r", os.path.join(ROOT, "methods/sel/compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
sys.path.insert(0, os.path.join(ROOT, "harness"))
spec2 = importlib.util.spec_from_file_location("prep_data_r", os.path.join(ROOT, "harness/prep_data.py"))
P = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(P)

argv = JOB_ARGV[1:]  # noqa: F821
NR = int(argv[0]) if argv else 3
NL = int(argv[1]) if len(argv) > 1 else 6
OUT = os.path.join(ROOT, "methods/sel/rheads.pt")
RULER_TASKS = ["qa_1", "qa_2", "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt"]
LB_TASKS = ["hotpotqa_e", "2wikimqa_e", "triviaqa_e", "multifieldqa_en_e", "qasper_e"]

used = set()
for f in ("dev", "test", "dev_ap", "test_ap", "hard"):
    p = os.path.join(ROOT, f"data/{f}.jsonl")
    if os.path.exists(p):
        used |= {json.loads(l)["id"] for l in open(p)}
rng = random.Random(777)
rows = []
for L in ["4096", "8192", "16384"]:
    by = {}
    for r in P.ruler_rows(L):
        if r["task"][6:] in RULER_TASKS:
            r["q_keep"] = r["question"]
            by.setdefault(r["task"], []).append(r)
    for t in sorted(by):
        rows += P.sample(by[t], NR, rng, used)
for t in LB_TASKS:
    rows += P.sample([dict(r, q_keep=r["question"]) for r in P.lb_rows(t)], NL, rng, used)
print(f"calibration rows: {len(rows)}", flush=True)


def q_cut(r):
    p = r["prompt_text"]
    c = p.rfind(r["q_keep"].strip())
    return c - 2 if p[c - 2:c] == "\n\n" else c


comp = M.KVCompressor(model, tok)  # noqa: F821
acc = torch.zeros(M.N_LAYERS, M.N_KV, device="cuda")
acc_task = {}
n = 0
t0 = time.time()
for r in rows:
    cut = q_cut(r)
    ctx = r["prompt_text"][:cut]
    enc = tok(ctx, return_tensors="pt", return_offsets_mapping=True)  # noqa: F821
    offs = enc["offset_mapping"][0].tolist()
    S = enc["input_ids"].shape[1]
    span = torch.zeros(S, dtype=torch.bool)
    for a in r["refs"]:
        a = str(a).strip().rstrip(".")
        if len(a) < 2:
            continue
        hits = [m.start() for m in re.finditer(re.escape(a), ctx, flags=re.I)]
        for h in hits:
            e = h + len(a)
            for ti, (o0, o1) in enumerate(offs):
                if o1 > h and o0 < e:
                    span[ti] = True
        if hits:
            break
    if not span.any() or span.float().mean() > 0.05:
        continue
    ids_t = enc["input_ids"].to("cuda")
    q_ids = tok(r["prompt_text"][cut:], add_special_tokens=False)["input_ids"]  # noqa: F821
    a_ids = tok(str(r["refs"][0]), add_special_tokens=False)["input_ids"][:32]  # noqa: F821
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids_t, past_key_values=cache, use_cache=True, logits_to_keep=1)  # noqa: F821
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(M.N_LAYERS)]
    del cache
    feed = q_ids + a_ids
    T = len(feed)
    spd = span.to("cuda")
    m = torch.zeros(M.N_LAYERS, M.N_KV, device="cuda")

    def scorer(li, q, Ka, scaling):
        qs = q.reshape(M.N_KV, M.GRP * T, M.HD)
        causal = (torch.arange(T, device="cuda")[None, :] > torch.arange(T, device="cuda").repeat(M.GRP)[:, None])[None]
        lg = torch.matmul(qs, Ka.transpose(1, 2)).float().mul_(scaling)
        lg[:, :, S:].masked_fill_(causal, float("-inf"))
        pr = torch.softmax(lg, -1)[:, :, :S]
        m[li] = pr[:, :, spd].sum(-1).mean(-1)

    with torch.no_grad():
        comp._tf(kv, feed, S, scorer)
    acc += m
    acc_task.setdefault(r["task"], torch.zeros_like(acc))
    acc_task[r["task"]] += m
    n += 1
    del kv
    torch.cuda.empty_cache()
print(f"used {n} rows in {time.time() - t0:.0f}s", flush=True)
rr = acc / max(n, 1)
torch.save({"r": rr.cpu(), "n": n, "by_task": {k: v.cpu() for k, v in acc_task.items()}}, OUT)
top = rr.flatten().topk(16)
print("top heads (layer, head, mass):", [(int(i) // 8, int(i) % 8, round(float(v), 3)) for v, i in zip(top.values, top.indices)])
print("per-layer mean:", [round(float(x), 3) for x in rr.mean(1)])
print("saved", OUT, flush=True)

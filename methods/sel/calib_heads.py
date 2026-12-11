"""Calibrate per-(layer, kv-head) score multipliers for KVzip selection (DuoAttention-style head budgets).

On calibration rows that are NOT in data/{dev,test,dev_ap,test_ap,hard}.jsonl (fresh RULER / LongBench samples):
  - KVzip scores s (one-pass repeat, as methods/tc) on the context-only cache;
  - "oracle" scores o: max attention prob that the question + gold-answer queries (teacher-forced on the full cache)
    put on each (layer, kv-head, token);
then fit w [36, 8] (multiplicative, log-space updates) so that the per-head kept counts of global top-k(s * w) match
those of global top-k(o) at the same keep fraction. Saves methods/sel/head_w.pt.

Job: --method script:methods/sel/calib_heads.py --script-args "<per_ruler_task_len> <per_lb_task> <keep>" --out x
"""
import importlib.util
import json
import os
import random
import sys
import time

import torch
from transformers.cache_utils import DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("selmod_c", os.path.join(ROOT, "methods/sel/compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
sys.path.insert(0, os.path.join(ROOT, "harness"))
spec2 = importlib.util.spec_from_file_location("prep_data_c", os.path.join(ROOT, "harness/prep_data.py"))
P = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(P)

argv = JOB_ARGV[1:]  # noqa: F821
NR = int(argv[0]) if argv else 3
NL = int(argv[1]) if len(argv) > 1 else 4
KEEPF = float(argv[2]) if len(argv) > 2 else 0.16
SCR = argv[3] if len(argv) > 3 else "single"     # "single" | "chunk_mean"
OUT = os.path.join(ROOT, "methods/sel/head_w.pt" if SCR == "single" else f"methods/sel/head_w_{SCR.replace('chunk_', 'ch')}.pt")
RULER_TASKS = ["qa_1", "qa_2", "cwe", "fwe", "niah_multikey_2", "niah_multikey_3", "niah_multivalue",
               "niah_multiquery", "vt"]
LB_TASKS = ["hotpotqa_e", "2wikimqa_e", "triviaqa_e", "passage_retrieval_en_e", "multifieldqa_en_e", "qasper_e"]

used = set()
for f in ("dev", "test", "dev_ap", "test_ap", "hard"):
    p = os.path.join(ROOT, f"data/{f}.jsonl")
    if os.path.exists(p):
        used |= {json.loads(l)["id"] for l in open(p)}
rng = random.Random(12345)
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
    # user content = context.strip() + "\n\n" + question.strip()
    c = p.rfind(r["q_keep"].strip())
    return c - 2 if p[c - 2:c] == "\n\n" else c


comp = M.KVCompressor(model, tok)  # noqa: F821
S_list, O_list = [], []
t0 = time.time()
for r in rows:
    cut = q_cut(r)
    ids_t = tok(r["prompt_text"][:cut], return_tensors="pt")["input_ids"].to("cuda")  # noqa: F821
    q_ids = tok(r["prompt_text"][cut:], add_special_tokens=False)["input_ids"]  # noqa: F821
    a_ids = tok(r["refs"][0], add_special_tokens=False)["input_ids"][:32]  # noqa: F821
    S = ids_t.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids_t, past_key_values=cache, use_cache=True, logits_to_keep=1)  # noqa: F821
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(M.N_LAYERS)]
    del cache
    ids = ids_t[0].tolist()
    start = 3 if ids and ids[0] == 151644 else 0
    if SCR == "single":
        s = comp.raw_scores(kv, ids, start, S, {"single"})["single"]
    else:
        s = comp.raw_scores(kv, ids, start, S, {"chunk"})["chunk_sum"]
    o = torch.zeros(M.N_LAYERS, M.N_KV, S, device="cuda")
    feed = q_ids + a_ids
    T = len(feed)

    def scorer(li, q, Ka, scaling):
        qs = q.reshape(M.N_KV, M.GRP * T, M.HD)
        causal = (torch.arange(T, device="cuda")[None, :] > torch.arange(T, device="cuda").repeat(M.GRP)[:, None])[None]
        lg = torch.matmul(qs, Ka.transpose(1, 2)).float().mul_(scaling)
        lg[:, :, S:].masked_fill_(causal, float("-inf"))
        o[li] = torch.softmax(lg, -1)[:, :, :S].amax(1)

    comp._tf(kv, feed, S, scorer)
    S_list.append(s.half().cpu())
    O_list.append(o.half().cpu())
    del kv, s, o
    torch.cuda.empty_cache()
print(f"scored {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


def counts(score, S, keep):
    forced = torch.zeros(S, dtype=torch.bool, device=score.device)
    forced[:M.N_SINK] = True
    forced[max(0, S - M.KEEP_LAST):] = True
    x = score.masked_fill(forced, float("inf"))
    nf = int(forced.sum())
    k = int(round(keep * M.N_LAYERS * M.N_KV * (S - nf))) + nf * M.N_LAYERS * M.N_KV
    th = x.flatten().topk(k).values[-1]
    return (x >= th).float().sum(-1) / S, x >= th          # [36, 8] kept fraction per head


tgt = torch.zeros(M.N_LAYERS, M.N_KV, device="cuda")
cov0 = 0.0
for s, o in zip(S_list, O_list):
    o = o.cuda().float()
    c, _ = counts(o, o.shape[-1], KEEPF)
    tgt += c
tgt /= len(O_list)
logw = torch.zeros(M.N_LAYERS, M.N_KV, device="cuda")


def evaluate(logw):
    cur = torch.zeros_like(tgt)
    cov = 0.0
    for s, o in zip(S_list, O_list):
        s = s.cuda().float()
        o = o.cuda().float()
        sw = (s / s.max().clamp_min(1e-30)) * logw.exp()[..., None]
        c, keep = counts(sw, s.shape[-1], KEEPF)
        cur += c
        # coverage: oracle attention mass (max-prob) captured, averaged over heads
        cov += float(((o * keep).sum(-1) / o.sum(-1).clamp_min(1e-9)).mean())
    return cur / len(S_list), cov / len(S_list)


hist = []
for it in range(25):
    cur, cov = evaluate(logw)
    err = float((cur - tgt).abs().sum() / tgt.sum())
    hist.append((it, round(cov, 4), round(err, 4)))
    print(f"it {it}: coverage {cov:.4f}  budget L1 mismatch {err:.3f}", flush=True)
    logw += 0.5 * (torch.log(tgt + 1e-4) - torch.log(cur + 1e-4))
    logw.clamp_(-6, 6)
cur, cov = evaluate(logw)
print(f"final: coverage {cov:.4f}", flush=True)
torch.save({"logw": logw.cpu(), "tgt": tgt.cpu(), "keep": KEEPF, "rows": [r["id"] for r in rows], "hist": hist},
           OUT)
print("saved", OUT, flush=True)

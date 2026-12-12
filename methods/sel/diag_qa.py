"""QA failure diagnosis (script job): is the answer-bearing span kept by KVzip 16% selection?
For every QA row of data/hard.jsonl (ruler qa_1/qa_2, lb hotpot/2wiki): locate the answer string (baseline prediction
if it scored, else refs) in the context, compute KVzip single-pass scores and the 16% global top-k mask, and the
attention of the question + baseline answer (teacher-forced on the full cache) on the context. Prints one JSON line
per sample to --out."""
import importlib.util
import json
import os
import re
import sys

import torch
from transformers.cache_utils import DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("selmod_q", os.path.join(ROOT, "methods/sel/compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.N_QCOMP = 1
comp = M.KVCompressor(model, tok)  # noqa: F821
OUT = os.path.join(ROOT, "results/sel_diag_qa.jsonl")
base = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results/hard_baseline.jsonl"))}
rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/hard.jsonl"))]
rows = [r for r in rows if r["task"] in ("ruler_qa_1", "ruler_qa_2", "lb_hotpotqa_e", "lb_2wikimqa_e")]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] for l in open(OUT)}
fo = open(OUT, "a")
for r in rows:
    if r["id"] in done:
        continue
    ctx = r["prompt_text"][:r["q_cut"]]
    enc = tok(ctx, return_tensors="pt", return_offsets_mapping=True)  # noqa: F821
    ids_t = enc["input_ids"].to("cuda")
    offs = enc["offset_mapping"][0].tolist()
    S = ids_t.shape[1]
    b = base.get(r["id"], {})
    cands = ([b["pred"].strip()] if b.get("score", 0) > 0 and b.get("pred") else []) + list(r["refs"])
    span = torch.zeros(S, dtype=torch.bool)
    ans = None
    for a in cands:
        a = a.strip().rstrip(".")
        if len(a) < 2:
            continue
        hits = [m.start() for m in re.finditer(re.escape(a), ctx, flags=re.I)]
        if not hits and len(a) > 40:
            a = a[:40]
            hits = [m.start() for m in re.finditer(re.escape(a), ctx, flags=re.I)]
        if hits:
            ans = a
            for h in hits:
                e = h + len(a)
                for ti, (o0, o1) in enumerate(offs):
                    if o1 > h and o0 < e:
                        span[ti] = True
            break
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids_t, past_key_values=cache, use_cache=True, logits_to_keep=1)  # noqa: F821
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(M.N_LAYERS)]
    ids = ids_t[0].tolist()
    start = 3 if ids[0] == 151644 else 0
    raw = comp.raw_scores(kv, ids, start, S, {"single"})
    s = raw["single"]
    pos = torch.arange(S, device="cuda")
    forced = (pos < M.N_SINK) | (pos >= S - M.KEEP_LAST)
    nf = int(forced.sum())
    k = int(round(0.16 * 288 * (S - nf))) + nf * 288
    sf = s.masked_fill(forced, float("inf"))
    thr = sf.flatten().topk(k).values[-1]
    keep = sf >= thr
    # percentile of each entry's score (1 = best)
    fl = s.flatten()
    rk = torch.empty_like(fl)
    rk[torch.argsort(fl)] = torch.arange(fl.numel(), device=fl.device, dtype=torch.float32) / fl.numel()
    pct = rk.view_as(s)
    # question (+ baseline answer) attention on the full cache
    qtext = r["prompt_text"][r["q_cut"]:] + (b.get("pred", "") or "")
    qids = tok(qtext, add_special_tokens=False)["input_ids"]  # noqa: F821
    comp.want_sum = True
    qmax, _ = comp._score(kv, qids, S)
    qsum = comp.last_ssum
    comp.want_sum = False
    qsum_ctx = qsum[..., start:]
    spd = span.to("cuda")
    out = dict(id=r["id"], task=r["task"], S=S, ans=ans, span_len=int(span.sum()),
               base=b.get("score"), keep_frac=round(float(keep.float().mean()), 4))
    if span.any():
        ks = keep[..., spd]                                                      # [36, 8, n]
        out["span_keep"] = round(float(ks.float().mean()), 3)
        out["span_keep_any_head"] = round(float(ks.any(1).float().mean()), 3)   # per (layer, token): kept in >=1 head
        out["span_keep_layers"] = [round(float(x), 2) for x in ks.float().mean((1, 2)).tolist()]
        out["span_pct_med"] = round(float(pct[..., spd].median()), 3)
        w = qsum[..., spd]
        out["span_qmass_share"] = round(float(w.sum() / qsum_ctx.sum()), 4)       # share of q-attention on the span
        out["span_keep_qw"] = round(float((w * ks).sum() / w.sum().clamp_min(1e-12)), 3)   # q-attention-weighted kept
        # heads that attend most to the span (top 16 (layer, head) by question mass on the span): kept fraction
        hm = w.sum(-1).flatten()
        top = hm.topk(16).indices
        out["span_keep_tophead"] = round(float(ks.flatten(0, 1)[top].float().mean()), 3)
    out["q_mass_cov"] = round(float((qsum_ctx * keep[..., start:]).sum() / qsum_ctx.sum()), 3)  # q-attention on kept
    fo.write(json.dumps(out) + "\n")
    fo.flush()
    print(json.dumps(out), flush=True)
    del kv, raw, cache, qsum, qmax
    torch.cuda.empty_cache()

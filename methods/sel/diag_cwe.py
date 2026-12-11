"""Where do single-pass KVzip and chunk_mean put their 16% budget on cwe contexts? (script job)
Prints kept fractions for: first 64 tokens (instruction), list-number tokens, word tokens, '.'/space tokens, and
per layer-group, plus how evenly each word occurrence is covered."""
import importlib.util
import json
import os

import torch
from transformers.cache_utils import DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("selmod_d", os.path.join(ROOT, "methods/sel/compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
comp = M.KVCompressor(model, tok)  # noqa: F821
rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/hard.jsonl"))]
rows = [r for r in rows if r["task"] == "ruler_cwe"][:3]
for r in rows:
    ids_t = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].to("cuda")  # noqa: F821
    S = ids_t.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids_t, past_key_values=cache, use_cache=True, logits_to_keep=1)  # noqa: F821
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(M.N_LAYERS)]
    ids = ids_t[0].tolist()
    raw = comp.raw_scores(kv, ids, 3, S, {"single", "chunk"})
    toks = [tok.decode([t]) for t in ids]  # noqa: F821
    isnum = torch.tensor([t.strip().isdigit() for t in toks], device="cuda")
    ispunct = torch.tensor([t.strip() in (".", "") for t in toks], device="cuda")
    isword = ~isnum & ~ispunct
    isword[:64] = False
    pos = torch.arange(S, device="cuda")
    print(r["id"], "S", S, "refs", r["refs"][:3], flush=True)
    for name, cfg in [("single", {"SCORER": "single"}), ("chunk_mean", {"SCORER": "chunk", "AGG": "mean"}),
                      ("union", {"SCORER": "union:single,chunk_sum"})]:
        s = M.combine_scores(raw, cfg, S, 0.16, 20)
        forced = (pos < M.N_SINK) | (pos >= S - M.KEEP_LAST)
        s = s.masked_fill(forced, float("inf"))
        k = int(round(0.16 * 288 * (S - 20))) + 20 * 288
        keep = s >= s.flatten().topk(k).values[-1]
        fr = keep.float().mean((0, 1))                                        # per token, over layers x heads
        lay = keep.float().mean((1, 2))
        # per word occurrence: fraction of (layer, head) entries kept, averaged over the word's tokens
        print(f"  {name:10s} instr(<64) {fr[:64].mean():.3f}  numbers {fr[isnum].mean():.3f}  "
              f"punct {fr[ispunct].mean():.3f}  words {fr[isword].mean():.3f}  "
              f"words>=5% {(fr[isword] > 0.05).float().mean():.3f}  "
              f"layers[0:6,6:18,18:30,30:36] {lay[:6].mean():.3f} {lay[6:18].mean():.3f} {lay[18:30].mean():.3f} "
              f"{lay[30:].mean():.3f}", flush=True)
    del kv, raw, cache
    torch.cuda.empty_cache()

"""Worst-case timing of methods/tcpa (or another method) on the longest hard samples, with a sync-timed breakdown.
Worker script job: --method script:tools/tcpa_time.py --script-args "methods/tcpa/compress.py 3 KEY=VAL,..." --out /dev/null
"""
import importlib.util, io, json, sys, time
from collections import defaultdict
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
path, nsamp = argv[1], int(argv[2])
over = dict(kv.split("=") for kv in argv[3].split(",")) if len(argv) > 3 and argv[3] else {}
spec = importlib.util.spec_from_file_location("m_time", f"{ROOT}/{path}")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
for k, v in over.items():
    setattr(M, k, eval(v))
print("overrides", over, torch.cuda.get_device_name(), flush=True)
comp_c = M.KVCompressor(model, tok)
comp_d = M.KVCompressor(model, tok)
T = defaultdict(float)


def timed(obj, name, key):
    f = getattr(obj, name)

    def w(*a, **k):
        torch.cuda.synchronize()
        t = time.time()
        r = f(*a, **k)
        torch.cuda.synchronize()
        T[key] += time.time() - t
        return r
    setattr(obj, name, w)


for c, tag in ((comp_c, "c"), (comp_d, "d")):
    for nm in ("_score", "_am", "_selfstudy", "_pc_pred", "_decode_stream", "_encode_kv", "_decode_layer_kv"):
        if hasattr(c, nm):
            timed(c, nm, f"{tag}{nm}")
rows = [json.loads(l) for l in open(f"{ROOT}/data/hard.jsonl")]
rows.sort(key=lambda r: -len(r["prompt_text"][:r["q_cut"]]))
worst = 0.0
for r in rows[:nsamp]:
    ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
    S = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(36)]
    T.clear()
    torch.cuda.synchronize()
    t0 = time.time()
    out = comp_c.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
    buf = io.BytesIO()
    torch.save(out, buf)
    torch.cuda.synchronize()
    tc = time.time() - t0
    nb = buf.tell()
    del out, kv, cache
    buf.seek(0)
    ld = torch.load(buf, weights_only=False)
    torch.cuda.synchronize()
    t1 = time.time()
    dec = comp_d.decompress(ld)
    torch.cuda.synchronize()
    td = time.time() - t1
    worst = max(worst, tc + td)
    print(f"{r['id']} S={S} ratio {36 * 2 * 8 * S * 128 * 2 / nb:.2f} t_comp {tc:.2f}s t_dec {td:.2f}s | "
          + " ".join(f"{k}={v:.2f}" for k, v in sorted(T.items())) + f" | stats {comp_c.last_stats}", flush=True)
    del dec, ld
    torch.cuda.empty_cache()
print(f"worst compress+decompress {worst:.2f}s  peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

"""Worst-case timing of methods/tcpa (or another method) on the longest hard samples, with a sync-timed breakdown.
Also checks encoder == decoder reconstruction bit-exactly (per layer / K,V chain) and reports peak memory.
Worker script job: --method script:tools/tcpa_time.py --script-args "methods/tcpa/compress.py 3 KEY=VAL,... [data]" --out /dev/null
"""
import importlib.util, io, json, sys, time
from collections import defaultdict
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
path, nsamp = argv[1], int(argv[2])
over = dict(kv.split("=") for kv in argv[3].split(",")) if len(argv) > 3 and argv[3] not in ("", "-") else {}
data = argv[4] if len(argv) > 4 else "hard"
CAP = float(argv[5]) if len(argv) > 5 else 0.0          # emulate a smaller card: cap PyTorch's allocator at CAP GiB
CHECK = (argv[6] != "0") if len(argv) > 6 else True     # encoder == decoder check (copies every chain to CPU: slow)
torch.cuda.set_per_process_memory_fraction(1.0)         # the worker process is reused: undo caps of earlier jobs
if CAP:
    torch.cuda.set_per_process_memory_fraction(CAP * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.empty_cache()
PK = {}
TOP = ("_score", "_score_chunks", "_am", "_selfstudy", "_encode_kv", "_decode_layer_kv")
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
        if name in TOP:
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        r = f(*a, **k)
        torch.cuda.synchronize()
        T[key] += time.time() - t
        if name in TOP:
            PK[key] = max(PK.get(key, 0.0), torch.cuda.max_memory_allocated() / 2**30)
        return r
    setattr(obj, name, w)


try:
    for c, tag in ((comp_c, "c"), (comp_d, "d")):
        timed(c.ecsq, "encode", f"{tag}_rans_enc")
        timed(c.ecsq, "decode", f"{tag}_rans_dec")
        for nm in ("_score", "_score_chunks", "_am", "_selfstudy", "_pc_pred", "_decode_stream", "_encode_kv", "_decode_layer_kv"):
            if hasattr(c, nm):
                timed(c, nm, f"{tag}{nm}")
    REC = {}


    def capture(c, tag):
        f = c._chain

        def w(li, wch, mt, dk, *a, Y=None, **k):
            r = f(li, wch, mt, dk, *a, Y=Y, **k)
            if tag == "c":
                REC[(li, wch)] = r[0].cpu()                  # CPU: keep GPU memory as in production
            else:
                d = float((REC.pop((li, wch)) - r[0].cpu()).abs().max()) if (li, wch) in REC else float("nan")
                REC[("diff", li, wch)] = d
            return r
        c._chain = w


    if CHECK:
        capture(comp_c, "c")
        capture(comp_d, "d")
    rows = [json.loads(l) for l in open(f"{ROOT}/data/{data}.jsonl")]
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
        PK.clear()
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
        diffs = [v for k, v in REC.items() if k[0] == "diff"]
        REC.clear()
        bad = sum(1 for d in diffs if not d == 0.0)
        print(f"{r['id']} S={S} ratio {36 * 2 * 8 * S * 128 * 2 / nb:.2f} t_comp {tc:.2f}s t_dec {td:.2f}s | "
              + " ".join(f"{k}={v:.2f}" for k, v in sorted(T.items())) + f" | enc==dec chains {len(diffs) - bad}/{len(diffs)}"
              + f" maxdiff {max(diffs) if diffs else -1} | peak GiB " + " ".join(f"{k}={v:.1f}" for k, v in sorted(PK.items()))
              + f" | reserved now {torch.cuda.memory_reserved() / 2**30:.1f} GiB | t_score {comp_c.last_stats.get('t_score')}"
              + f" t_am {comp_c.last_stats.get('t_am')}", flush=True)
        del dec, ld
        torch.cuda.empty_cache()
    print(f"worst compress+decompress {worst:.2f}s (cap {CAP} GiB)")
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)   # never leave the cap in the (shared) worker process

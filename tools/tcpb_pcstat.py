"""Where does tcpb's decode time go? Pattern-count stats of _pc_pred + torch.profiler table of one decompress.
Worker script job: --method script:tools/tcpb_pcstat.py --script-args "methods/tcpb__am20b136/compress.py" --out /dev/null
"""
import importlib.util, io, json, sys, time
from collections import Counter
import torch
from torch.profiler import profile, ProfilerActivity
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
torch.cuda.set_per_process_memory_fraction(1.0)
spec = importlib.util.spec_from_file_location("m_pcstat", f"{ROOT}/{argv[1]}")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
print(torch.cuda.get_device_name(), flush=True)
comp_c = M.KVCompressor(model, tok)
comp_d = M.KVCompressor(model, tok)
ST = []
f0 = comp_d._pc_pred


def w(li, tb, X, av, *a):
    m = X.shape[0]
    code = (av.long() << torch.arange(m, device=av.device)[:, None]).sum(0)
    ST.append((m, int(torch.unique(code).numel()), X.shape[1]))
    return f0(li, tb, X, av, *a)


rows = [json.loads(l) for l in open(f"{ROOT}/data/test.jsonl")]
rows.sort(key=lambda r: -len(r["prompt_text"][:r["q_cut"]]))
r = rows[0]
ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
S = ids.shape[1]
cache = DynamicCache()
with torch.no_grad():
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(36)]
out = comp_c.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
buf = io.BytesIO()
torch.save(out, buf)
del out, kv, cache
torch.cuda.empty_cache()
for it in range(3):
    buf.seek(0)
    c = torch.load(buf, weights_only=False)
    if it == 1:
        comp_d._pc_pred = w
    else:
        comp_d._pc_pred = f0
    ctx = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if it == 2 else None
    if ctx:
        ctx.__enter__()
    torch.cuda.synchronize()
    t = time.time()
    dec = comp_d.decompress(c)
    torch.cuda.synchronize()
    if ctx:
        ctx.__exit__(None, None, None)
    print(f"decompress it{it} {time.time() - t:.2f}s", flush=True)
    del dec, c
Ps = [p for _, p, _ in ST]
print("pc_pred calls", len(ST), "sum P", sum(Ps), "max P", max(Ps), "sum P*n?", "hist m:", sorted(Counter(m for m, _, _ in ST).items()))
print("P quantiles", sorted(Ps)[len(Ps) // 2], sorted(Ps)[int(len(Ps) * .9)], sorted(Ps)[-5:])
print("chunks of PC_PCHUNK:", sum(-(-p // M.PC_PCHUNK) for p in Ps), "rows sum", sum(n for _, _, n in ST))
ka = ctx.key_averages()
print(ka.table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=70))
print(ka.table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=70))
print("total ops (calls):", sum(e.count for e in ka))

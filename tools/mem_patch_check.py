"""Verify tools/patch_tcpa_mem.py is output-identical and measure peak memory.
Worker script job: --method script:tools/mem_patch_check.py --script-args "OLD.py NEW.py [sample_idx]" --out /dev/null
Compresses the longest hard sample (or sample_idx) with OLD twice and NEW once, from identical cloned caches;
compares torch.save bytes and reports torch.cuda.max_memory_allocated per run.
"""
import importlib.util, io, json, hashlib, sys
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
old_p, new_p = argv[1], argv[2]
model, tok = globals()["model"], globals()["tok"]
import kvbench  # noqa: E402

if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:                  # needs a big card: requeue
    import os
    n = len([f for f in os.listdir(f"{ROOT}/queue") if f.startswith("00_memchk_retry")])
    open(f"{ROOT}/queue/00_memchk_retry{n}.job", "w").write(
        f"--method script:tools/mem_patch_check.py --script-args '{' '.join(argv[1:])}' --out /dev/null")
    print("small GPU -> requeued", flush=True)
    raise SystemExit(0)
rows = [json.loads(l) for l in open(f"{ROOT}/data/hard.jsonl")]
if len(argv) > 3:
    r = rows[int(argv[3])]
else:
    r = max(rows, key=lambda x: x["q_cut"])
ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()


def mod(p, tag):
    spec = importlib.util.spec_from_file_location(tag, f"{ROOT}/{p}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.KVCompressor(model, tok)


c0 = mod(old_p, "m_old0")
kv0, q0, W = kvbench.prefill(model, c0, ids)
kv0 = [(k.cpu(), v.cpu()) for k, v in kv0]
q0 = [q.cpu() if q is not None else None for q in q0] if q0 is not None else None
print(f"sample {r['id']} S={ids.shape[1]} gpu={torch.cuda.get_device_name()}", flush=True)
res = []
for tag, p in (("old_a", old_p), ("old_b", old_p), ("new", new_p)):
    comp = mod(p, f"m_{tag}")
    kv = [(k.cuda(), v.cuda()) for k, v in kv0]
    qs = [q.cuda() if q is not None else None for q in q0] if q0 is not None else None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    c = comp.compress(kv, qs, {"input_ids": ids.clone(), "context_length": ids.shape[1], "query_window": W})
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    buf = io.BytesIO()
    torch.save(c, buf)
    h = hashlib.md5(buf.getvalue()).hexdigest()
    res.append(h)
    print(f"{tag}: bytes={buf.getbuffer().nbytes} md5={h} peak_alloc={peak:.2f} GiB", flush=True)
    del c, kv, qs, comp
    torch.cuda.empty_cache()
print(f"old deterministic: {res[0] == res[1]}   new == old: {res[2] == res[0]}", flush=True)

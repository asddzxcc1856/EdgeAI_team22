"""Cross-process / cross-GPU decompress reproducibility check for a submission.
Worker script job, two phases (run phase 2 as a separate job, ideally on another worker/GPU):
  --method script:tools/xproc_check.py --script-args "enc submissions/X/compress.py 3" --out /dev/null
  --method script:tools/xproc_check.py --script-args "dec submissions/X/compress.py" --out /dev/null
enc: prefill hard samples (context only), compress, torch.save to scratch_x/, record per-layer sums of the decompressed
     K/V (fresh instance, same process). dec: fresh module import + instance, torch.load, decompress, compare.
"""
import importlib.util, json, os, sys, hashlib
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
phase, path = argv[1], argv[2]
OUT = f"{ROOT}/scratch_x"
os.makedirs(OUT, exist_ok=True)
model, tok = globals()["model"], globals()["tok"]


def fresh(tag):
    spec = importlib.util.spec_from_file_location(f"sub_{tag}", f"{ROOT}/{path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.KVCompressor(model, tok)


def digest(dec):
    sums = []
    for layer in dec:
        sums.append([float(t.float().sum()) for t in layer])
    h = hashlib.md5()
    for layer in dec:
        for t in layer:
            h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest(), sums


dev_name = torch.cuda.get_device_name()
if phase == "enc":
    n = int(argv[3])
    rows = [json.loads(l) for l in open(f"{ROOT}/data/hard.jsonl")]
    pick = [rows[0], rows[40], rows[-1]][:n]
    meta = []
    for i, r in enumerate(pick):
        import kvbench
        ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
        comp = fresh(f"e{i}")
        kv, queries, W = kvbench.prefill(model, comp, ids)
        c = comp.compress(kv, queries, {"input_ids": ids.clone(), "context_length": ids.shape[1], "query_window": W})
        del kv, queries
        torch.save(c, f"{OUT}/c{i}.pt")
        del c
        c = torch.load(f"{OUT}/c{i}.pt", weights_only=False)
        dref = fresh(f"d{i}").decompress(c)
        h, sums = digest(dref)
        torch.save([tuple(t.cpu() for t in layer) for layer in dref], f"{OUT}/d{i}.pt")
        del dref
        meta.append({"i": i, "id": r.get("id"), "S": ids.shape[1], "md5": h, "sums": sums, "gpu": dev_name})
        print(f"enc {i} {r.get('id')} S={ids.shape[1]} md5={h} gpu={dev_name}", flush=True)
    json.dump(meta, open(f"{OUT}/meta.json", "w"))
else:
    meta = json.load(open(f"{OUT}/meta.json"))
    if len(argv) > 3 and argv[3] == "samegpu" and meta[0]["gpu"] != dev_name:
        n = len([f for f in os.listdir(f"{ROOT}/queue") if f.startswith("00_xdec_retry")])
        open(f"{ROOT}/queue/00_xdec_retry{n}.job", "w").write(
            f"--method script:tools/xproc_check.py --script-args 'dec {path} samegpu' --out /dev/null")
        print(f"dec: on {dev_name}, need {meta[0]['gpu']} -> requeued", flush=True)
        meta = []
    for m in meta:
        c = torch.load(f"{OUT}/c{m['i']}.pt", weights_only=False)
        dec = fresh(f"x{m['i']}").decompress(c)
        h, sums = digest(dec)
        ref = torch.load(f"{OUT}/d{m['i']}.pt", weights_only=False) if os.path.exists(f"{OUT}/d{m['i']}.pt") else None
        if ref is not None:
            mx = max(float((a.float() - b.to(a.device).float()).abs().max()) for la, lb in zip(dec, ref) for a, b in zip(la[:2], lb[:2]))
            sc = max(float(b.float().abs().max()) for lb in ref for b in lb[:2])
            print(f"   max |elem diff| {mx:.4g} (max |value| {sc:.4g})", flush=True)
        md = max(abs(a - b) for x, y in zip(sums, m["sums"]) for a, b in zip(x, y))
        print(f"dec {m['i']} {m['id']} enc_gpu={m['gpu']} dec_gpu={dev_name} identical={h == m['md5']} "
              f"max_layer_sum_diff={md:.4g}", flush=True)

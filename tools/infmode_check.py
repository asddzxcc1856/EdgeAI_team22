"""Reproduce the grader's compress() RuntimeError and verify the INFMODE_FIX.
Worker script job: --method script:tools/infmode_check.py --script-args "OLD.py NEW.py [hard_idx]" --out /dev/null
Cases on one hard sample (default: shortest):
  ref     OLD, prefill + compress under no_grad (our harness)          -> md5 R
  old_inf OLD, prefill + compress under inference_mode (grader?)       -> expect RuntimeError at L.backward()
  new_inf NEW under inference_mode                                     -> md5 must == R
  new_ng  NEW under no_grad                                            -> md5 must == R
  new_grd NEW with autograd on, CPU-roundtripped cache (official compress_worker style) -> md5 must == R
then decompresses new_inf's payload under inference_mode with a fresh module and compares to ref's decode.
"""
import hashlib, importlib.util, io, json, sys, traceback
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
old_p, new_p = argv[1], argv[2]
model, tok = globals()["model"], globals()["tok"]
import kvbench  # noqa: E402

rows = [json.loads(l) for l in open(f"{ROOT}/data/hard.jsonl")]
r = rows[int(argv[3])] if len(argv) > 3 else min(rows, key=lambda x: x["q_cut"])
ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()


def mod(p, tag):
    spec = importlib.util.spec_from_file_location(tag, f"{ROOT}/{p}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.KVCompressor(model, tok)


def md5(obj):
    b = io.BytesIO(); torch.save(obj, b); return hashlib.md5(b.getvalue()).hexdigest()


def digest(kv):
    h = hashlib.md5()
    for layer in kv:
        for t in layer:
            if torch.is_tensor(t):
                h.update(t.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


print(f"sample {r['id']} S={ids.shape[1]} gpu={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
c0 = mod(old_p, "m_pre")
with torch.no_grad():
    kv_ng, q_ng, W = kvbench.prefill(model, c0, ids)
with torch.inference_mode():
    kv_inf, q_inf, _ = kvbench.prefill(model, c0, ids)
print("prefill inference tensors:", kv_inf[0][0].is_inference(), flush=True)
info = lambda: {"input_ids": ids.clone(), "context_length": ids.shape[1], "query_window": W}


def run(tag, p, mode, kv, qs):
    comp = mod(p, f"m_{tag}")
    kv = [(k.clone(), v.clone()) for k, v in kv] if mode != "grad" else [(k.cpu().clone().cuda(), v.cpu().clone().cuda()) for k, v in kv]
    qs = [q.clone() if q is not None else None for q in qs] if qs is not None else None
    try:
        if mode == "inf":
            with torch.inference_mode():
                c = comp.compress(kv, qs, info())
        elif mode == "ng":
            with torch.no_grad():
                c = comp.compress(kv, qs, info())
        else:
            c = comp.compress(kv, qs, info())
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"{tag}: {type(e).__name__} at {tb.filename.split('/')[-1]}:{tb.lineno} `{tb.line}`: {str(e)[:200]}", flush=True)
        return None
    h = md5(c)
    print(f"{tag}: md5={h}", flush=True)
    return c, h


ref = run("ref", old_p, "ng", kv_ng, q_ng)
run("old_inf", old_p, "inf", kv_inf, q_inf)
ni = run("new_inf", new_p, "inf", kv_inf, q_inf)
nn = run("new_ng", new_p, "ng", kv_ng, q_ng)
ng = run("new_grd", new_p, "grad", kv_ng, q_ng)
R = ref[1] if ref else None
print("RESULT new_inf==ref:", bool(ni and ni[1] == R), " new_ng==ref:", bool(nn and nn[1] == R),
      " new_grd==ref:", bool(ng and ng[1] == R), flush=True)
if ni and ref:
    with torch.inference_mode():
        d_new = mod(new_p, "m_dec_new").decompress(ni[0])
    with torch.no_grad():
        d_ref = mod(old_p, "m_dec_ref").decompress(ref[0])
    print("RESULT decode(new_inf) == decode(ref):", digest(d_new) == digest(d_ref), flush=True)

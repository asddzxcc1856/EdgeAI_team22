"""Reproduce / localize the tcpc crash ("unspecified launch failure" in _pc_pred) on one sample, kvbench path.
Instrumented: host sync + finiteness checks around every _pc_pred / rANS encode / chain call; on a CUDA error the
inputs of _encode_kv (CPU copies) are saved to DUMP and the worker process is killed (a dead CUDA context would
otherwise fail every later queued job in 0 s).
Worker script job: --method script:tools/tcpc_repro.py
  --script-args "methods/tcpc__un64am16b136hbkv/compress.py dev ruler16384_vt_4813 RANS_GRAPH=True[,K=V..] DUMP|-" --out /dev/null
"""
import importlib.util, io, json, os, socket, sys, time, traceback
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
sys.path.insert(0, f"{ROOT}/harness")
import kvbench  # noqa: E402

argv = globals().get("JOB_ARGV", sys.argv)
path, data, sid, over, dump = argv[1], argv[2], argv[3], argv[4], argv[5]
HOSTS = argv[6].split(",") if len(argv) > 6 and argv[6] != "-" else []   # optional: only run on these host prefixes
BOUNCE = int(argv[7]) if len(argv) > 7 else 0
if HOSTS and not any(socket.gethostname().startswith(h) for h in HOSTS):
    import subprocess
    if BOUNCE < 300:
        args = " ".join(argv[1:7] + [str(BOUNCE + 1)])
        tmp = f"{ROOT}/queue/tcpc_repro_b{BOUNCE + 1}_{os.getpid()}.tmp"
        open(tmp, "w").write(f'--method script:tools/tcpc_repro.py --script-args "{args}" --out /dev/null\n')
        subprocess.Popen(["bash", "-c", f"sleep 10; mv {tmp} {ROOT}/queue/00_a_tcpc_repro_b{BOUNCE + 1}.job"],
                         start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"host {socket.gethostname()} not in {HOSTS}: re-queued", flush=True)
SKIP = bool(HOSTS) and not any(socket.gethostname().startswith(h) for h in HOSTS)
over = dict(kv.split("=") for kv in over.split(",")) if over not in ("", "-") else {}
spec = importlib.util.spec_from_file_location("m_repro", f"{ROOT}/{path}")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
for k, v in over.items():
    setattr(M, k, eval(v))
print(f"host {socket.gethostname()} {torch.cuda.get_device_name()} overrides {over}", flush=True)
torch.cuda.set_per_process_memory_fraction(1.0)
LOG = []
SAVE = {}


def fin(t):
    return bool(torch.isfinite(t).all()) if torch.is_tensor(t) and t.is_floating_point() else True


def main():
    torch.manual_seed(0)
    cc = M.KVCompressor(model, tok)
    torch.manual_seed(0)
    cd = M.KVCompressor(model, tok)
    f_pred, f_enc, f_ekv = cc._pc_pred, cc.ecsq.encode, cc._encode_kv

    def pred(li, tb, X, av, Db, Ubs, G, n, dev, pids, inv, P):
        torch.cuda.synchronize()
        bad = [nm for nm, t in (("X", X), ("Db", Db), ("Ubs", Ubs), ("G", G)) if not fin(t)]
        im, ix = (int(inv.min()), int(inv.max())) if inv.numel() else (0, -1)
        info = (li, tb, X.shape[0], n, P, im, ix, bad, float(Db.abs().min()) if Db.numel() else 0.0,
                float(G.abs().max()) if G.numel() else 0.0)
        LOG.append(info)
        if bad or ix >= max(P, 1) or im < 0:
            print("SUSPICIOUS pc_pred", info, flush=True)
        r = f_pred(li, tb, X, av, Db, Ubs, G, n, dev, pids, inv, P)
        torch.cuda.synchronize()
        if not fin(r):
            print("non-finite prediction", info, flush=True)
        return r

    def enc(sym, k):
        torch.cuda.synchronize()
        print(f"  rANS encode N={sym.numel()} k range {int(k.min())}..{int(k.max())} sym range {int(sym.min())}.."
              f"{int(sym.max())}", flush=True)
        r = f_enc(sym, k)
        torch.cuda.synchronize()
        return r

    def ekv(getK, getV, keep_tc, kbl, vbl):
        torch.cuda.synchronize()
        SAVE.update(kv=[(k.cpu(), v.cpu()) for k, v in SAVE.pop("kvref")], keep=keep_tc.cpu(), kbl=kbl.cpu() if torch.is_tensor(kbl) else kbl,
                    vbl=vbl.cpu() if torch.is_tensor(vbl) else vbl)
        print("encode_kv budgets: K", (kbl.min().item(), kbl.max().item()) if torch.is_tensor(kbl) else kbl[:3],
              "V", (vbl.min().item(), vbl.max().item()) if torch.is_tensor(vbl) else vbl[:3],
              "kept per head min/max", int(keep_tc.sum(-1).min()), int(keep_tc.sum(-1).max()), flush=True)
        return f_ekv(getK, getV, keep_tc, kbl, vbl)

    cc._pc_pred, cc.ecsq.encode, cc._encode_kv = pred, enc, ekv
    cd._pc_pred = pred
    r = [json.loads(l) for l in open(f"{ROOT}/data/{data}.jsonl") if json.loads(l)["id"] == sid][0]
    ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].to("cuda")
    kv, queries, W = kvbench.prefill(model, cc, ids)
    SAVE["kvref"] = kv                                                   # bf16 cache after AM (in place) is saved
    S = ids.shape[1]
    t0 = time.time()
    try:
        out = cc.compress(kv, queries, {"input_ids": ids.clone(), "context_length": S, "query_window": W})
        torch.cuda.synchronize()
        buf = io.BytesIO()
        torch.save(out, buf)
        print(f"compress OK {time.time() - t0:.1f}s bytes {buf.tell()} ratio {36 * 2 * 8 * S * 128 * 2 / buf.tell():.2f}"
              f" graph_err {M._ECSQ.graph_err!r}", flush=True)
        del out, kv, queries
        buf.seek(0)
        dec = cd.decompress(torch.load(buf, weights_only=False))
        torch.cuda.synchronize()
        print("decompress OK", flush=True)
    except Exception:
        traceback.print_exc()
        print("last pc_pred calls:", *LOG[-4:], sep="\n  ", flush=True)
        if dump != "-" and SAVE:
            torch.save(SAVE, dump)
            print("saved encode_kv inputs to", dump, flush=True)
        print("killing worker process (CUDA context likely dead)", flush=True)
        sys.stdout.flush()
        os._exit(3)
    print("pc_pred calls", len(LOG), "max P", max(x[4] for x in LOG), flush=True)


try:
    if not SKIP:
        main()
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)

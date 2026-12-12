"""Dump data for the offline rate-distortion harness (tools/rd_eval.py).
Per sample: prefill context + question + first reference answer (kvbench path), keep the queries of the question /
answer tokens (eval queries = what the model really asks), the full-context attention reference for them, then run
the method's compress() on the context cache and capture, right before coding: the final selection scores, the
budgets, and the post-AM kv at kept (+ raw) positions.
Worker script job: --method script:tools/rd_dump.py --script-args "methods/X/compress.py data id1,id2,... OUTDIR" --out /dev/null
"""
import importlib.util, json, os, socket, sys, time
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
sys.path.insert(0, f"{ROOT}/harness")
import kvbench  # noqa: E402

argv = globals().get("JOB_ARGV", sys.argv)
path, data, ids_, outdir = argv[1], argv[2], argv[3].split(","), argv[4]
os.makedirs(outdir, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(1.0)
spec = importlib.util.spec_from_file_location("m_rddump", f"{ROOT}/{path}")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
print(f"host {socket.gethostname()} {torch.cuda.get_device_name()}", flush=True)
HD, NKV, GRP = 128, 8, 4


class _W:
    def __init__(self, w):
        self.query_window = w


@torch.no_grad()
def ref_attn(q, K, V):
    """q [W, 32, 128] (RoPE'd), K/V [8, S, 128] -> o [W, 32, 128], lse [W, 32] (fp32, context only)"""
    W = q.shape[0]
    qg = q.view(W, NKV, GRP, HD).permute(1, 0, 2, 3).reshape(NKV, W * GRP, HD).float()
    lg = torch.matmul(qg, K.float().transpose(1, 2)) * HD ** -0.5           # [8, W*4, S]
    lse = torch.logsumexp(lg, -1)
    o = torch.matmul(torch.softmax(lg, -1), V.float())
    return (o.view(NKV, W, GRP, HD).permute(1, 0, 2, 3).reshape(W, 32, HD),
            lse.view(NKV, W, GRP).permute(1, 0, 2).reshape(W, 32))


def main():
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/data/{data}.jsonl")}
    for sid in ids_:
        r = rows[sid]
        ctx = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].to("cuda")
        refs = r["refs"]
        if isinstance(refs, str):
            try:
                refs = eval(refs)
            except Exception:
                refs = [refs]
        ans = refs[0] if isinstance(refs, (list, tuple)) and refs else str(refs)
        if isinstance(ans, (list, tuple)):
            ans = " ".join(map(str, ans))
        qa = tok(r["prompt_text"][r["q_cut"]:] + str(ans), add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        S, W = ctx.shape[1], qa.shape[1]
        kv, queries, _ = kvbench.prefill(model, _W(W), torch.cat([ctx, qa], 1))
        q = [queries[li][0].transpose(0, 1).contiguous() for li in range(36)]           # [W, 32, 128]
        kv = [(k[:, :, :S].contiguous(), v[:, :, :S].contiguous()) for k, v in kv]
        torch.cuda.empty_cache()
        o_full, lse_full = zip(*[ref_attn(q[li], kv[li][0][0], kv[li][1][0]) for li in range(36)])
        cap = {}
        f_pr, f_ekv = M._pct_rank, None
        raw = []

        ranks = []

        def pr(x):
            raw.append(x.float().cpu())
            r_ = f_pr(x)
            ranks.append(r_.float().cpu())                                    # GPU tie-breaking, as in compress
            return r_
        M._pct_rank = pr
        cc = M.KVCompressor(model, tok)
        f_score = cc._score

        def sc(kv_, feed, S_):
            s, Qc = f_score(kv_, feed, S_)
            cap["s_kvzip"] = s.float().cpu()
            return s, Qc
        cc._score = sc
        f_ekv = cc._encode_kv

        def ekv(getK, getV, keep_tc, kbl, vbl):
            cap["mt"] = keep_tc.cpu()
            cap["kbl"] = kbl.cpu() if torch.is_tensor(kbl) else kbl
            cap["vbl"] = vbl.cpu() if torch.is_tensor(vbl) else vbl
            return f_ekv(getK, getV, keep_tc, kbl, vbl)
        cc._encode_kv = ekv
        t0 = time.time()
        out = cc.compress(kv, None, {"input_ids": ctx.clone(), "context_length": S, "query_window": 64})
        torch.cuda.synchronize()
        tcomp = time.time() - t0
        nraw = int(out["nraw"])
        keep = torch.zeros(36, NKV, S, dtype=torch.bool)
        for z in out["masks"]:
            keep |= M._zunpack(z, S, "cpu")
        keep[..., :nraw] = True
        kk = keep.cuda()
        Kk = [kv[li][0][0][kk[li]].cpu() for li in range(36)]                 # post-AM, bf16, [n_kept, 128]
        Vk = [kv[li][1][0][kk[li]].cpu() for li in range(36)]
        s_final = None
        if M.SCORER == "union" and len(raw) >= 2:
            s_final = torch.maximum(ranks[-2], ranks[-1]) + 1e-6
        elif "s_kvzip" in cap:
            s_final = cap["s_kvzip"]
        import io
        buf = io.BytesIO()
        torch.save(out, buf)
        d = dict(id=sid, task=r["task"], S=S, nraw=nraw, keep=keep, K=Kk, V=Vk, s=s_final, s_kvzip=cap.get("s_kvzip"),
                 raw_scores=raw[-2:], mt=cap["mt"], kbl=cap["kbl"], vbl=cap["vbl"], q=[x.half().cpu() for x in q],
                 o_full=[x.cpu() for x in o_full], lse_full=[x.cpu() for x in lse_full], bytes=buf.tell(),
                 method=path)
        torch.save(d, f"{outdir}/{sid}.pt")
        M._pct_rank = f_pr
        print(f"{sid} S={S} W={W} kept {int(keep.sum())} bytes {buf.tell()} ratio {36*2*8*S*128*2/buf.tell():.2f} "
              f"compress {tcomp:.1f}s -> {outdir}/{sid}.pt", flush=True)
        del kv, queries, q, out, cc, Kk, Vk, o_full, lse_full
        torch.cuda.empty_cache()


try:
    main()
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)

"""Offline rate-distortion harness on dumps from tools/rd_dump.py (no model forward: selection and AM are frozen in
the dump, only the coder runs). For every config: bytes (torch.save of compress output) and attention distortion of
the eval queries (question + answer tokens) over the decoded cache, relative to the uncompressed post-AM kept cache
(Dq: quantization only) and to the full context (Df). Also checks the recomputed keep set equals the dump's.
Worker script job: --method script:tools/rd_eval.py
  --script-args "DUMPDIR CONFIGS [ids|all]" --out /dev/null
  CONFIGS = name=methods/x/compress.py@K1=V1@K2=V2;name2=...   (overrides eval'd, no spaces)
"""
import importlib.util, io, json, math, os, socket, sys, time
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
ddir, cfgs = argv[1], argv[2]
only = argv[3].split(",") if len(argv) > 3 and argv[3] != "all" else None
torch.cuda.set_per_process_memory_fraction(1.0)
HD, NKV, GRP = 128, 8, 4
dev = torch.device("cuda")
MODS = {}


def load(path):
    if path not in MODS:
        spec = importlib.util.spec_from_file_location(f"m_rd{len(MODS)}", f"{ROOT}/{path}")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        MODS[path] = (m, dict(vars(m)))
    m, base = MODS[path]
    for k, v in base.items():                                            # reset module globals to file defaults
        if k.isupper():
            setattr(m, k, v)
    return m


def parse(c):
    name, rest = c.split("=", 1)
    parts = rest.split("@")
    over = dict(p.split("=", 1) for p in parts[1:])
    return name, parts[0], over


@torch.no_grad()
def attn(q, K, V, M):
    """q [W, 32, 128]; K/V [8, L, 128]; M [8, L] bool or None -> o [W, 32, 128], lse [W, 32]"""
    W = q.shape[0]
    qg = q.view(W, NKV, GRP, HD).permute(1, 0, 2, 3).reshape(NKV, W * GRP, HD).float()
    lg = torch.matmul(qg, K.float().transpose(1, 2)) * HD ** -0.5
    if M is not None:
        lg = lg.masked_fill(~M[:, None, :], float("-inf"))
    lse = torch.logsumexp(lg, -1)
    o = torch.matmul(torch.softmax(lg, -1), V.float())
    return (o.view(NKV, W, GRP, HD).permute(1, 0, 2, 3).reshape(W, 32, HD),
            lse.view(NKV, W, GRP).permute(1, 0, 2).reshape(W, 32))


def compact(Kk, keep_l):
    """dumped kept rows (row-major over [8, S]) -> [8, L, 128], mask [8, L]"""
    cnt = keep_l.sum(-1)
    L = int(cnt.max())
    out = torch.zeros(NKV, L, HD, dtype=Kk.dtype, device=Kk.device)
    M = torch.arange(L, device=Kk.device)[None] < cnt[:, None]
    out[M] = Kk
    return out, M


def rel(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum().clamp_min(1e-30))


def main():
    files = sorted(f for f in os.listdir(ddir) if f.endswith(".pt"))
    if only:
        files = [f for f in files if f[:-3] in only]
    configs = [parse(c) for c in cfgs.split(";")]
    print(f"host {socket.gethostname()} {torch.cuda.get_device_name()} samples {len(files)} configs "
          f"{[c[0] for c in configs]}", flush=True)
    agg = {c[0]: [] for c in configs}
    for f in files:
        d = torch.load(f"{ddir}/{f}", map_location="cpu", weights_only=False)
        S, keep = d["S"], d["keep"].to(dev)
        kv = []
        for li in range(36):
            K = torch.zeros(1, NKV, S, HD, dtype=torch.bfloat16, device=dev)
            V = torch.zeros_like(K)
            K[0][keep[li]] = d["K"][li].to(dev)
            V[0][keep[li]] = d["V"][li].to(dev)
            kv.append((K, V))
        q = [x.to(dev).float() for x in d["q"]]
        ref, refkv = [], []
        for li in range(36):
            Kc, Mc = compact(d["K"][li].to(dev), keep[li])
            Vc, _ = compact(d["V"][li].to(dev), keep[li])
            ref.append(attn(q[li], Kc, Vc, Mc))
            del Kc, Vc, Mc
        sel_f = sum(rel(ref[li][0], d["o_full"][li].to(dev)) for li in range(36)) / 36
        # W_o-projected outputs (what the residual stream sees): global relative error over all layers
        Wo = [model.model.layers[li].self_attn.o_proj.weight for li in range(36)]
        proj = lambda li, o: torch.matmul(o.reshape(o.shape[0], -1).to(Wo[li].dtype), Wo[li].t()).float()
        yref = [proj(li, ref[li][0]) for li in range(36)]
        yfull = [proj(li, d["o_full"][li].to(dev)) for li in range(36)]
        ey = sum(float((y ** 2).sum()) for y in yfull)
        selw = sum(float(((a - b) ** 2).sum()) for a, b in zip(yref, yfull)) / ey
        for name, path, over in configs:
            M = load(path)
            for k, v in over.items():
                setattr(M, k, eval(v))
            M.AM, M.SCORER, M.REFIT_V, M.SELFQ_GEN = False, "kvzip", False, False
            torch.manual_seed(0)
            cc = M.KVCompressor(model, tok)
            # selection frozen to the dump's keep set (the dumped union ranks are tie-broken differently on CPU):
            # kept entries score in [1, 2] (ordered by the dumped score, for tier splits), others 0
            s = keep.float() * (1 + d["s"].to(dev).float().clamp(0, 1))
            cc._score = lambda kv_, feed, S_, s=s: (s, None)
            SY = {}
            if name.startswith("!"):                                          # dump coded symbols of some layers
                f_ch = cc._chain

                def chw(li, w, mt, dk, pl, Y=None, f_ch=f_ch, **k):
                    r = f_ch(li, w, mt, dk, pl, Y=Y, **k)
                    if Y is not None and li % 6 == 0:
                        hs = [h for h in range(NKV) if pl["n"][h] > 0]
                        for h, (s_, cm, *_) in zip(hs, r[3]):
                            SY[(li, w, h)] = (pl[w][h][0].cpu(), s_.cpu(), cm.cpu())
                    return r
                cc._chain = chw
            torch.cuda.synchronize()
            t0 = time.time()
            out = cc.compress(kv, None, {"input_ids": torch.zeros(1, S, dtype=torch.long, device=dev),
                                         "context_length": S, "query_window": 64})
            buf = io.BytesIO()
            torch.save(out, buf)
            torch.cuda.synchronize()
            t1 = time.time()
            if SY:
                os.makedirs(f"{ddir}/syms", exist_ok=True)
                side = {w: {k_: out[w][0][k_].cpu() for k_ in ("m", "c", "d")} for w in "kv"}
                parts = {w: [len(x) for x in out["k"][0]["w"]] for w in "k"}
                torch.save(dict(sym=SY, side=side, S=S, k_lo=M.K_LO, nbytes=buf.tell(),
                                stream_words=sum(x.numel() for x in out["k"][0]["w"]), parts=parts),
                           f"{ddir}/syms/{d['id']}__{name[1:]}.pt")
            k2 = torch.zeros(36, NKV, S, dtype=torch.bool, device=dev)
            for z in out["masks"]:
                k2 |= M._zunpack(z, S, dev)
            k2[..., :int(out["nraw"])] = True
            same = bool((k2 == keep).all())
            buf.seek(0)
            torch.manual_seed(0)
            cd = M.KVCompressor(model, tok)
            dec = cd.decompress(torch.load(buf, weights_only=False))
            torch.cuda.synchronize()
            t2 = time.time()
            dq = df = dl = ek = ev = wq = wf = 0.0
            dql = []
            for li in range(36):
                it = dec[li]
                Mo = it[2][0] if len(it) > 2 else None
                Kr, Mr = compact(d["K"][li].to(dev), keep[li])
                Vr, _ = compact(d["V"][li].to(dev), keep[li])
                Kr, Vr = Kr.float(), Vr.float()
                Mo_ = Mo if Mo is not None else torch.ones_like(Mr)
                if it[0][0].shape == Kr.shape and bool((Mo_ == Mr).all()):
                    ek += rel(it[0][0].float()[Mr], Kr[Mr]) / 36
                    ev += rel(it[1][0].float()[Mr], Vr[Mr]) / 36
                else:
                    ek = ev = float("nan")
                o, lse = attn(q[li], it[0][0], it[1][0], Mo)
                r_ = rel(o, ref[li][0])
                dq += r_ / 36
                dql.append(10 * math.log10(max(r_, 1e-30)))
                df += rel(o, d["o_full"][li].to(dev)) / 36
                y = proj(li, o)
                wq += float(((y - yref[li]) ** 2).sum()) / ey
                wf += float(((y - yfull[li]) ** 2).sum()) / ey
                dl += float(((lse - ref[li][1]) ** 2).mean()) / 36
            nb = buf.tell()
            ratio = 36 * 2 * NKV * S * HD * 2 / nb
            agg[name].append((nb, dq, df, dl, ratio, wq, wf))
            print(f"{d['id']:34s} {name:14s} bytes {nb:9d} ratio {ratio:6.2f} Wq {10*math.log10(wq):7.2f} Wf "
                  f"{10*math.log10(wf):7.2f} (sel {10*math.log10(selw):7.2f}) Dq {10*math.log10(dq):7.2f} dB "
                  f"Df {10*math.log10(df):7.2f} dB (sel-only {10*math.log10(sel_f):7.2f}) lse {dl:.2e} "
                  f"Dq(layer-dB-mean) {sum(dql)/36:6.2f} worst {sorted(range(36), key=lambda i: -dql[i])[:4]} "
                  f"{[round(x, 1) for x in sorted(dql)[-4:][::-1]]} keep_same {same} eK {10*math.log10(ek) if ek == ek else ek:6.2f} eV {10*math.log10(ev) if ev == ev else ev:6.2f} "
                  f"t {t1-t0:.1f}/{t2-t1:.1f}s", flush=True)
            del out, dec, cc, cd, buf
            torch.cuda.empty_cache()
        del kv, d, ref
        torch.cuda.empty_cache()
    print("SUMMARY (sum bytes, mean Dq/Df dB over samples, mean lse err)")
    for name, v in agg.items():
        if not v:
            continue
        print(f"  {name:14s} bytes {sum(x[0] for x in v):11d} meanratio {sum(x[4] for x in v)/len(v):6.2f} "
              f"Dq {sum(10*math.log10(x[1]) for x in v)/len(v):7.2f} dB Df {sum(10*math.log10(x[2]) for x in v)/len(v):7.2f} dB "
              f"lse {sum(x[3] for x in v)/len(v):.2e} Wq {sum(10*math.log10(x[5]) for x in v)/len(v):7.2f} "
              f"Wf {sum(10*math.log10(x[6]) for x in v)/len(v):7.2f}", flush=True)


try:
    main()
finally:
    torch.cuda.set_per_process_memory_fraction(1.0)

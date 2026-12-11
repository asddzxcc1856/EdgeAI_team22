"""Predictive coding study, step 2: closed-loop rate-distortion of conditional (predictive) coding on top of tce's ECSQ.
Dev samples, tce selection at KEEP; everything in tc's per-head y-space (y = F (x - mu)). For each (layer, head) group
the target's kept vectors get a linear MMSE prediction from already-DECODED vectors of the same token (only blocks kept
for that token are available), the residual is coded with tce's ECSQ (per-group mean + scale, budget B bits/vector),
and the decoded vector = prediction + decoded residual. Predictor: W = C_tA (C_AA + N_A)^-1 from calibration
covariances (scratch_pc/calib_cov.pt) mapped to y-space; N_A = model quantization noise of the inputs (computable by a
decoder from the stored scale/step codes). Only the top-r y components (PCA order) are predicted / used as inputs.
Schemes (K coded before V; heads in natural order):
  K:  Kind (tce), Kx (cross-head: from decoded K of heads < h kept for the token)
  V:  Vind (tce), Vx (from decoded V of heads < h), Vk (from the same entry's decoded K), Vkx (from decoded K of all
      heads kept for the token (Kx decode) + decoded V of heads < h)
Worker script job: --method script:tools/pc_eval.py --script-args "0.22 2 96,128,160 128,32 u" --out /dev/null
"""
import importlib.util, json, math, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
keep, nsamp = float(argv[1]), int(argv[2])
BUDGETS = [int(x) for x in argv[3].split(",")]
VARS = argv[4].split(",")                     # covariance models: "full" or a rank R (rank-R + exact diagonal, on correlations)
COVSET = argv[5] if len(argv) > 5 else "u"
OFF = int(argv[6]) if len(argv) > 6 else 0
torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda")
L, H, HD = 36, 8, 128
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, f"{ROOT}/{path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = load_mod("methods/tce/compress.py", "tce_pc_eval")
M.KEEP = keep
comp = M.KVCompressor(model, tok)
E = comp.ecsq
fq = E.freq.view(E.NK, E.A).float() / 65536
rr = 2.0 ** ((torch.arange(E.NK, device=dev) + E.k_lo).float() / E.nsub)
DK = (rr ** 2 - (fq * E.rec.view(E.NK, E.A) ** 2).sum(1)).clamp_min(1e-6)   # model MSE per table, in step^2 units
cap = {}


def enc(getX, which, keep_tc, budget):
    if which == "k":
        cap["mt"] = keep_tc.clone()
    return {}


comp._encode = enc
cal = torch.load(f"{ROOT}/scratch_pc/calib_cov.pt")
Cx_all = cal[f"cov_{COVSET}"]                                                  # [36, 2048, 2048] cpu


def code(res, B):
    """tce ECSQ on residual rows [n, 128] -> (decoded [n, 128], bits, model noise [128])"""
    n = res.shape[0]
    mean = res.mean(0).half().float()
    u = res - mean
    sd = u.pow(2).mean(0).sqrt()
    cs = E.scale_code(sd)[None]
    cd = E.alloc(cs, B)
    k = cs[0] - cd[0] - E.k_lo
    cm = k >= 0
    step = float(torch.exp2(cd[0].float() / E.nsub))
    uh = torch.zeros_like(u)
    bits = 0.0
    if bool(cm.any()):
        kk = k[cm][None].expand(n, -1)
        sym = E.quantize(u[:, cm] / step, kk)
        uh[:, cm] = E.dequant(sym, kk) * step
        bits = float((16 - torch.log2(E.freq[kk * E.A + sym].float())).sum())
    noise = torch.where(cm, DK[k.clamp(0, E.NK - 1)] * step * step, sd * sd)
    return mean + uh, bits, noise


def chain(Y, mt, tbase, Cy, B, r, cross, sources):
    """Y [8, S, 128] target y; mt [8, S] kept; tbase 0 (K) / 1024 (V) index base in Cy;
    sources: list of (Yd [8,S,128], mt, noise [8,128], mean [8,128], base, mode 'own'|'all').
    Returns decoded [8,S,128], noise [8,128], mean [8,128], bits, per-group (rel, n)"""
    dec = torch.zeros_like(Y)
    noise = torch.zeros(H, HD, device=dev)
    means = torch.zeros(H, HD, device=dev)
    bits, groups = 0.0, []
    ar = torch.arange(r, device=dev)
    for h in range(H):
        t = mt[h].nonzero().flatten()
        n = t.numel()
        if n == 0:
            continue
        y = Y[h, t]
        blocks = []                                   # (avail [n] bool, rows [n, 128], noise [128], mean [128], idx base)
        if cross:
            for a in range(h):
                blocks.append((mt[a, t], dec[a, t], noise[a], means[a], tbase + a * HD))
        for Yd, ms, ns, mn, base, mode in sources:
            for a in (range(H) if mode == "all" else [h]):
                blocks.append((ms[a, t], Yd[a, t], ns[a], mn[a], base + a * HD))
        pred = torch.zeros_like(y)
        if blocks:
            code_ = torch.zeros(n, dtype=torch.long, device=dev)
            for j, b in enumerate(blocks):
                code_ |= b[0].long() << j
            tidx = tbase + h * HD + ar
            for pid in code_.unique().tolist():
                if pid == 0:
                    continue
                rows = (code_ == pid).nonzero().flatten()
                bl = [b for j, b in enumerate(blocks) if (pid >> j) & 1]
                idx = torch.cat([b[4] + ar for b in bl])
                CAA = Cy[idx][:, idx] + torch.diag(torch.cat([b[2][:r] for b in bl]))
                CAA.diagonal().add_(1e-6 * float(CAA.diagonal().mean()))
                CtA = Cy[tidx][:, idx]
                try:
                    W = torch.linalg.solve(CAA.double(), CtA.T.double()).float()          # [|A| r, r]
                except RuntimeError:
                    continue
                X = torch.cat([b[1][rows, :r] - b[3][:r] for b in bl], 1)
                pred[rows, :r] = X @ W
        rec, b_, d = code(y - pred, B)
        yt = pred + rec
        dec[h, t] = yt
        noise[h] = d
        means[h] = yt.mean(0)
        bits += b_
        den = float(((y - y.mean(0)) ** 2).sum())
        groups.append((float(((y - yt) ** 2).sum()) / max(den, 1e-30), n))
    return dec, noise, means, bits, groups


rows = [json.loads(l) for l in open(f"{ROOT}/data/dev.jsonl")]
want = ["ruler_niah_multikey_3", "lb_hotpotqa_e", "ruler_qa_1", "ruler_vt", "lb_qasper_e", "ruler_fwe"]
pick = [next(r for r in rows if r["task"] == t) for t in want if any(r["task"] == t for r in rows)][OFF:OFF + nsamp]
acc = {}                                      # (scheme, r, B) -> [bits, nvec, [rel...]]
for r_ in pick:
    ids = tok(r_["prompt_text"][:r_["q_cut"]], return_tensors="pt")["input_ids"].cuda()
    S = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(L)]
    with torch.no_grad():
        comp.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
    mt_all = cap["mt"]
    cos, sin = M._rope_cs(torch.arange(S, device=dev), comp.inv_freq)
    log(f"sample {r_['id']} S={S} kept {float(mt_all.float().mean()):.3f} "
        f"heads/kept-token {float(mt_all.sum(1).float().sum() / mt_all.any(1).sum()):.2f}")
    with torch.no_grad():
        for li in range(L):
            Xk = kv[li][0][0].float()
            Xk = Xk * cos - M._rot_half(Xk) * sin
            Yk = torch.matmul(Xk - comp.mu["k"][li][:, None], comp.F["k"][li].transpose(1, 2))
            Yv = torch.matmul(kv[li][1][0].float() - comp.mu["v"][li][:, None], comp.F["v"][li].transpose(1, 2))
            del Xk
            Bm = torch.block_diag(*comp.F["k"][li], *comp.F["v"][li])                    # [2048, 2048]
            Cy = Bm @ Cx_all[li].to(dev) @ Bm.T
            mt = mt_all[li]
            Cvar = {}
            for v in VARS:
                if v == "full":
                    Cvar[v] = Cy
                    continue
                d = Cy.diagonal().clamp_min(1e-12).sqrt()
                Cn = Cy / d[:, None] / d[None]
                ev, U = torch.linalg.eigh(Cn.double())
                U, ev = U[:, -int(v):].float(), ev[-int(v):].float()
                Cr = (U * ev) @ U.T
                Cr.diagonal().copy_(torch.ones(2048, device=dev))
                Cvar[v] = Cr * d[:, None] * d[None]
            for B in BUDGETS:
                res = {}
                kd = chain(Yk, mt, 0, Cy, B, 128, False, [])
                res["Kind"] = kd
                res["Vind"] = chain(Yv, mt, 1024, Cy, B, 128, False, [])
                for v, Cv in Cvar.items():
                    kx = chain(Yk, mt, 0, Cv, B, 128, True, [])
                    res[f"Kx_{v}"] = kx
                    res[f"Vkx_{v}"] = chain(Yv, mt, 1024, Cv, B, 128, True, [(kx[0], mt, kx[1], kx[2], 0, "all")])
                for name, (_, _, _, bits, groups) in res.items():
                    a = acc.setdefault((name, B), [0.0, 0, []])
                    a[0] += bits
                    a[1] += sum(n for _, n in groups)
                    a[2] += [g for g, n in groups if n >= 16]
            del Yk, Yv, Cy
            if li % 6 == 5:
                log("layer", li)
    del kv, cache
    torch.cuda.empty_cache()

torch.save(acc, f"{ROOT}/scratch_pc/res_eval_{COVSET}_{keep}_{OFF}.pt")
names = sorted({k[0] for k in acc}, key=lambda s: (s[0], len(s), s))
print(f"\n== KEEP {keep}, cov {COVSET}, {len(pick)} samples: bits/vector (stream) | mean rel MSE | saving at equal D vs ind")
for w in "KV":
    base = [(acc[(f"{w}ind", B)][0] / acc[(f"{w}ind", B)][1], sum(acc[(f"{w}ind", B)][2]) / len(acc[(f"{w}ind", B)][2]))
            for B in BUDGETS]
    def rate_at(D):          # baseline rate for distortion D (log-linear interpolation / extrapolation)
        xs = [b[0] for b in base]; ys = [math.log(b[1]) for b in base]
        ld = math.log(D)
        i = 0 if ld > ys[0] else (len(xs) - 2 if ld < ys[-1] else max(j for j in range(len(xs) - 1) if ys[j] >= ld))
        return xs[i] + (ld - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    for nm in [x for x in names if x.startswith(w)]:
        row = f"{nm:7s}"
        for B in BUDGETS:
            a = acc[(nm, B)]
            R, D = a[0] / a[1], sum(a[2]) / len(a[2])
            row += f" | B{B}: {R:6.1f}b {D:.4f} {100 * (1 - R / rate_at(D)):+5.1f}%"
        print(row)

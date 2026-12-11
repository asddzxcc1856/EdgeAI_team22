"""VQ prototype, step 2: rate-distortion of scalar (tc) vs vector quantization on collected y-coefficients.
Data: scratch_vq/{calib,dev}_L<li>.pt from tools/vq_proto_collect.py (KVzip-kept entries, KEEP=0.16).
Distortion: relative MSE in y-space per (sample, layer, head) group = sum err^2 / sum (y - group mean)^2,
averaged over groups (n >= 16 vectors). Rates in bits per 128-d vector (64..192 = 0.5..1.5 bits/dim).

Worker script jobs (no model use):
  "train k"            universal PQ ladders (block dims 1,2,4,8,16; 2^1..2^16 codewords) on calib normalized z
  "eval k L1 L2 ..."   scalar tc, Gaussian R(D) bound, ECSQ (Gaussian-model arithmetic coding), PQ layouts
  "stage1 k"           learned full-128-d VQ stage (per layer 2^8..2^12, per head 2^8) + scalar residual
  "diag k"             per-(layer, head) trained 8-d codebooks vs universal, natural PCA order
"""
import importlib.util, json, math, os, sys, time
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
SC = os.environ.get("VQ_SC", f"{ROOT}/scratch_vq")
argv = globals().get("JOB_ARGV", sys.argv)
mode, which = argv[1], argv[2]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
spec = importlib.util.spec_from_file_location("tc_vqp_mod", f"{ROOT}/methods/tc/compress.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
LV, MID, DT = M._lloyd_tables(8, dev)
GAIN = DT[:-1] - DT[1:]
RATES = [64, 96, 128, 160, 192]
L, H, HD = 36, 8, 128
MIN_N = 16
NCAL = len(json.load(open(f"{SC}/calib_info.json")))
CAL_TRAIN = (0, NCAL - 2)          # calib samples used for training; the last 2 are held out for D tables
CAL_HOLD = (NCAL - 2, NCAL)
torch.manual_seed(0)
T0 = time.time()


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ data
def load(split, li, sids=None):
    d = torch.load(f"{SC}/{split}_L{li:02d}.pt")
    Y = d[which].to(dev).float()
    s = d["s"].to(dev).long()
    h = d["h"].to(dev).long()
    if sids is not None:
        m = (s >= sids[0]) & (s < sids[1])
        Y, s, h = Y[m], s[m], h[m]
    uq, grp = torch.unique(s * H + h, return_inverse=True)
    return Y, grp, uq.numel(), uq % H


def stats(Y, grp, G):
    """tc normalization: per-group mean (fp16) and std (fp16) over the group's vectors"""
    n = torch.bincount(grp, minlength=G).float()
    mean = (torch.zeros(G, HD, device=dev).index_add_(0, grp, Y) / n[:, None])
    var = torch.zeros(G, HD, device=dev).index_add_(0, grp, (Y - mean[grp]) ** 2) / n[:, None]
    u = Y - mean.half().float()[grp]
    sd = var.sqrt().clamp_min(1e-6).half().float()
    return u, sd, n


def gsum(x, grp, G):
    return torch.zeros(G, device=dev).index_add_(0, grp, x)


# ------------------------------------------------------------------ scalar (tc)
def alloc_scalar(var, B, gain=GAIN):
    g = var[..., None] * gain
    f = g.flatten(1)
    idx = f.topk(min(B, f.shape[1]), dim=1).indices
    sel = torch.zeros_like(f, dtype=torch.bool).scatter_(1, idx, True)
    return sel.view_as(g).sum(-1)


def scalar_err(u, sd, grp, bits):
    s = sd[grp]
    z = u / s
    bn = bits[grp]
    zh = torch.zeros_like(z)
    for b in range(1, 9):
        m = bn == b
        if bool(m.any()):
            zh[m] = LV[b][torch.bucketize(z[m], MID[b])]
    return ((z - zh) ** 2 * s * s).sum(1)


def rd_bound(var, B):
    """Gaussian reverse water-filling: relative distortion at B bits per vector, per group"""
    lv = var.clamp_min(1e-20).log()
    lo = torch.full((var.shape[0],), -80.0, device=dev)
    hi = lv.max(1).values
    for _ in range(80):
        mid = (lo + hi) / 2
        R = (0.5 * (lv - mid[:, None]) / math.log(2)).clamp_min(0).sum(1)
        big = R > B
        lo = torch.where(big, mid, lo)
        hi = torch.where(big, hi, mid)
    th = hi.exp()
    return torch.minimum(var, th[:, None]).sum(1) / var.sum(1)


SQ2 = math.sqrt(2.0)


def _ecsq(u, s, step):
    """uniform mid-tread quantizer with step [N,1]; rate = -log2 P_gauss(bin), recon = Gaussian bin centroid"""
    q = torch.round(u / step)
    a = (q - 0.5) * step / s
    b = (q + 0.5) * step / s
    pos = q >= 0
    p = torch.where(pos, 0.5 * (torch.erfc(a / SQ2) - torch.erfc(b / SQ2)),
                    0.5 * (torch.erfc(-b / SQ2) - torch.erfc(-a / SQ2)))
    pc = p.clamp_min(1e-30)
    rate = -torch.log2(pc)
    phi = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    cen = torch.where(p > 1e-9, s * (phi(a) - phi(b)) / pc, q * step)
    return rate.sum(1), ((u - cen) ** 2).sum(1)


def ecsq_err(u, sd, grp, G, n, B, chunk=1 << 16):
    s = sd[grp]
    lo = sd.min(1).values.log() - 6
    hi = sd.max(1).values.log() + 5
    def run(lstep):
        R = torch.empty(u.shape[0], device=dev)
        E = torch.empty_like(R)
        st = lstep.exp()[grp][:, None]
        for i in range(0, u.shape[0], chunk):
            R[i:i + chunk], E[i:i + chunk] = _ecsq(u[i:i + chunk], s[i:i + chunk], st[i:i + chunk])
        return R, E
    for _ in range(28):
        mid = (lo + hi) / 2
        R, _ = run(mid)
        big = gsum(R, grp, G) / n > B
        lo = torch.where(big, mid, lo)
        hi = torch.where(big, hi, mid)
    R, E = run(hi)
    return E, gsum(R, grp, G) / n


# ------------------------------------------------------------------ k-means / VQ
def assign(X, C, w=None):
    """nearest codeword (optionally weighted metric sum_i w_i (x_i - c_i)^2) -> (idx, err)"""
    K = C.shape[0]
    chunk = max(256, (1 << 27) // K)
    idx = torch.empty(X.shape[0], dtype=torch.long, device=dev)
    c2 = (C * C).sum(1)
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk]
        if w is None:
            dist = torch.addmm(c2[None], x, C.T, alpha=-2.0)
        else:
            ww = w[i:i + chunk]
            dist = torch.addmm(ww @ (C * C).T, ww * x, C.T, alpha=-2.0)
        idx[i:i + chunk] = dist.argmin(1)
        del dist
    e = (X - C[idx]) ** 2
    err = (e * w).sum(1) if w is not None else e.sum(1)
    return idx, err


def kmeans(X, K, iters):
    n = X.shape[0]
    if n <= K:
        return X.clone()
    C = X[torch.randperm(n, device=dev)[:K]].clone()
    for it in range(iters):
        idx, _ = assign(X, C)
        cnt = torch.bincount(idx, minlength=K).float()
        S = torch.zeros_like(C).index_add_(0, idx, X)
        emp = cnt == 0
        C = torch.where(emp[:, None], X[torch.randint(0, n, (K,), device=dev)], S / cnt.clamp_min(1)[:, None])
    return C


def parse_layout(s):
    out, off = [], 0
    for part in s.split(","):
        d, c = part.split("x")
        for _ in range(int(c)):
            out.append((off, int(d)))
            off += int(d)
    assert off == HD, s
    return out


DIMS = [1, 2, 4, 8, 16]
BMAX = {1: 8, 2: 16, 4: 16, 8: 16, 16: 16}
if os.environ.get("VQ_SMOKE"):
    L, BMAX = 2, {d: min(v, 5) for d, v in BMAX.items()}


def sorted_z(u, sd, grp):
    order = sd.argsort(1, descending=True)
    og = order[grp]
    z = (u / sd[grp]).gather(1, og)
    w = (sd * sd).gather(1, order)
    return z, w, og


# ------------------------------------------------------------------ modes
if mode == "train":
    """universal codebook ladders on calib z (normalized, per-group sorted by std), pooled over layers/positions"""
    tr, ho = [], []
    for li in range(L):
        for sids, dst, cap in ((CAL_TRAIN, tr, 80000), (CAL_HOLD, ho, 8000)):
            Y, grp, G, _ = load("calib", li, sids)
            u, sd, n = stats(Y, grp, G)
            ok = n[grp] >= MIN_N
            z, _, _ = sorted_z(u, sd, grp)
            z = z[ok]
            z = z[torch.randperm(z.shape[0], device=dev)[:cap]]
            dst.append(z.half())
            del Y, u, z
    tr = torch.cat(tr)
    ho = torch.cat(ho)
    log("train vectors", tr.shape, "holdout", ho.shape, "z var", float(tr.float().var()))
    books, Dtab = {}, {}
    for d in DIMS:
        Xt = tr.view(-1, d)
        Xh = ho.view(-1, d).float()
        Xh = Xh[torch.randint(0, Xh.shape[0], (min(200000, Xh.shape[0]),), device=dev)]
        books[d], Dtab[d] = {}, [float((Xh ** 2).mean())]
        for b in range(1, BMAX[d] + 1):
            K = 1 << b
            nt = min(Xt.shape[0], max(64 * K, 200000), 3_000_000)
            X = Xt[torch.randint(0, Xt.shape[0], (nt,), device=dev)].float()
            C = kmeans(X, K, 25 if b <= 10 else (15 if b <= 13 else 10))
            _, e = assign(Xh, C)
            books[d][b] = C.half().cpu()
            Dtab[d].append(float(e.mean()) / d)
            del X
            log(f"d={d:2d} b={b:2d} ntrain={nt:8d} D/dim(holdout)={Dtab[d][-1]:.4f} "
                f"({10 * math.log10(Dtab[d][-1]):6.2f} dB, rate {b / d:.3f} b/dim)")
    torch.save({"books": books, "D": Dtab}, f"{SC}/pq_{which}.pt")
    log("saved")

elif mode == "eval":
    layouts = argv[3:]
    pq = torch.load(f"{SC}/pq_{which}.pt")
    books = {d: {b: C.to(dev).float() for b, C in bb.items()} for d, bb in pq["books"].items()}
    Dt = {d: torch.tensor(v, device=dev) for d, v in pq["D"].items()}
    res = {}            # (method, B) -> list of per-group rel (layer-major)
    lay_of = []         # layer index per group entry
    rate_ecsq = {}
    t_enc, n_enc = 0.0, 0
    for li in range(L):
        Y, grp, G, hh = load("dev", li)
        u, sd, n = stats(Y, grp, G)
        den = gsum((u * u).sum(1), grp, G)
        ok = n >= MIN_N
        lay_of += [li] * int(ok.sum())
        var = sd * sd
        def put(name, B, rel):
            res.setdefault((name, B), []).extend(rel[ok].tolist())
        for B in RATES:
            put("scalar", B, gsum(scalar_err(u, sd, grp, alloc_scalar(var, B)), grp, G) / den)
            put("RDgauss", B, rd_bound(var, B))
            E, R = ecsq_err(u, sd, grp, G, n, B)
            put("ECSQ", B, gsum(E, grp, G) / den)
            rate_ecsq.setdefault(B, []).extend(R[ok].tolist())
        z, w, _ = sorted_z(u, sd, grp)
        for lay in layouts:
            blocks = parse_layout(lay)
            W = torch.stack([w[:, o:o + d].sum(1) for o, d in blocks], 1)                 # [G, nb]
            gains = torch.full((G, len(blocks), 16), -1.0, device=dev)
            for j, (o, d) in enumerate(blocks):
                Dd = Dt[d] * d
                gains[:, j, :BMAX[d]] = W[:, j:j + 1] * (Dd[:-1] - Dd[1:])[None]
            for B in RATES:
                f = gains.flatten(1)
                idx = f.topk(min(B, f.shape[1]), dim=1).indices
                sel = torch.zeros_like(f, dtype=torch.bool).scatter_(1, idx, True) & (f > 0)
                bits = sel.view_as(gains).sum(-1)
                err = (z * z * w[grp]).sum(1)                                              # start: all zero
                sync(); t = time.time()
                for j, (o, d) in enumerate(blocks):
                    bj = bits[grp, j]
                    for b in bj.unique().tolist():
                        if b == 0:
                            continue
                        m = bj == b
                        x = z[m, o:o + d]
                        ww = w[grp[m], o:o + d]
                        _, e = assign(x, books[d][b], ww)
                        err[m] -= (x * x * ww).sum(1) - e
                sync()
                if lay == layouts[0] and B == 128:
                    t_enc += time.time() - t; n_enc += u.shape[0]
                put(f"PQ[{lay}]", B, gsum(err, grp, G) / den)
        del Y, u, z, w
        if li % 6 == 5:
            log("layer", li)
    lay_of = torch.tensor(lay_of)
    torch.save({"res": res, "layer": lay_of, "rate_ecsq": rate_ecsq}, f"{SC}/res_eval_{which}.pt")
    meth = sorted({m for m, _ in res}, key=lambda m: ({"scalar": 0, "ECSQ": 2, "RDgauss": 3}.get(m, 1), m))
    sc = {B: torch.tensor(res[("scalar", B)]).mean().item() for B in RATES}
    def eq_rate(D):     # scalar rate with the same mean rel D (log-linear interpolation / extrapolation)
        xs, ys = RATES, [math.log(sc[B]) for B in RATES]
        ld = math.log(D)
        if ld > ys[0]:
            return xs[0] + (ld - ys[0]) * (xs[1] - xs[0]) / (ys[1] - ys[0])
        for i in range(len(xs) - 1):
            if ys[i] >= ld >= ys[i + 1] or i == len(xs) - 2:
                return xs[i] + (ld - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    print(f"\n== {which.upper()}  mean rel MSE over {len(lay_of)} (sample, layer, head) groups; "
          f"[dB vs scalar | scalar-equivalent bits/dim]")
    print(f"{'method':34s}" + "".join(f"{B / 128:>26.3f}" for B in RATES))
    for m in meth:
        row = f"{m:34s}"
        for B in RATES:
            D = torch.tensor(res[(m, B)]).mean().item()
            row += f"   {D:.4f} [{10 * math.log10(sc[B] / D):+5.2f} | {eq_rate(D) / 128:5.2f}]"
        print(row)
    print("ECSQ actual mean rate (bits/vector):", {B: round(sum(v) / len(v), 1) for B, v in rate_ecsq.items()})
    print(f"PQ[{layouts[0]}] encode at 1 b/dim: {t_enc:.2f}s for {n_enc} vectors -> "
          f"{t_enc / n_enc * 755000 * 2:.2f}s est. for 16k tok x 36 x 8 x 16% (K+V)")
    for B in (96, 128):
        print(f"per-layer mean rel MSE at {B / 128:.2f} b/dim (scalar / best PQ / ECSQ / RD):")
        best = min((m for m in meth if m.startswith("PQ")), key=lambda m: torch.tensor(res[(m, B)]).mean().item())
        row = []
        for li in range(L):
            sel = lay_of == li
            vals = [torch.tensor(res[(m, B)])[sel].mean().item() for m in ("scalar", best, "ECSQ", "RDgauss")]
            row.append((vals[0], li, vals))
        row.sort(reverse=True)
        for _, li, v in row[:6]:
            print(f"   worst L{li:02d}: " + " / ".join(f"{x:.4f}" for x in v))
        print("   best PQ =", best)

elif mode == "stage1":
    """learned full-vector VQ stage (in y metric space, scale-normalized per group) + scalar tc on the residual"""
    cfgs = [("layer", 8), ("layer", 10), ("layer", 12), ("head", 8)]
    res = {}
    e1 = {}
    for li in range(L):
        Y, grp, G, hh = load("calib", li, CAL_TRAIN)
        u, sd, n = stats(Y, grp, G)
        rho = (sd * sd).mean(1).sqrt()
        x = u / rho[grp][:, None]
        hv = hh[grp]
        books = {}
        for kind, b in cfgs:
            if kind == "layer":
                books[(kind, b)] = kmeans(x, 1 << b, 20)
            else:
                books[(kind, b)] = [kmeans(x[hv == h], 1 << b, 25) for h in range(H)]
        del Y, u, x
        Y, grp, G, hh = load("dev", li)
        u, sd, n = stats(Y, grp, G)
        den = gsum((u * u).sum(1), grp, G)
        ok = n >= MIN_N
        rho = (sd * sd).mean(1).sqrt()
        x = u / rho[grp][:, None]
        hv = hh[grp]
        def put(name, B, rel):
            res.setdefault((name, B), []).extend(rel[ok].tolist())
        for B in RATES + [8, 10, 12]:
            put("scalar", B, gsum(scalar_err(u, sd, grp, alloc_scalar(sd * sd, B)), grp, G) / den)
        for kind, b in cfgs:
            if kind == "layer":
                idx, _ = assign(x, books[(kind, b)])
                c = books[(kind, b)][idx]
            else:
                c = torch.zeros_like(x)
                for h in range(H):
                    m = hv == h
                    if bool(m.any()):
                        i2, _ = assign(x[m], books[(kind, b)][h])
                        c[m] = books[(kind, b)][h][i2]
            r = u - c * rho[grp][:, None]
            put(f"VQ1-{kind}{b} alone", b, gsum((r * r).sum(1), grp, G) / den)
            rm = torch.zeros(G, HD, device=dev).index_add_(0, grp, r) / n[:, None]
            rv = torch.zeros(G, HD, device=dev).index_add_(0, grp, (r - rm[grp]) ** 2) / n[:, None]
            rsd = rv.sqrt().clamp_min(1e-6).half().float()
            for B in RATES:
                put(f"VQ1-{kind}{b} + scalar", B, gsum(scalar_err(r, rsd, grp, alloc_scalar(rsd * rsd, B - b)), grp, G) / den)
        del Y, u, x
        if li % 6 == 5:
            log("layer", li)
    torch.save(res, f"{SC}/res_stage1_{which}.pt")
    mean = lambda k: torch.tensor(res[k]).mean().item()
    print(f"\n== {which.upper()} stage-1 learned VQ (memory fp16: layer2^12 = {36 * 4096 * 128 * 2 / 2**20:.0f} MiB, "
          f"layer2^10 = {36 * 1024 * 256 / 2**20:.0f} MiB, head2^8 = {288 * 256 * 256 / 2**20:.0f} MiB per K or V)")
    print("stage alone (b bits) vs scalar with b bits:")
    for kind, b in cfgs:
        print(f"   {kind}{b}: VQ {mean((f'VQ1-{kind}{b} alone', b)):.4f}  scalar {mean(('scalar', b)):.4f}")
    print(f"{'method':28s}" + "".join(f"{B / 128:>18.3f}" for B in RATES))
    for m in ["scalar"] + [f"VQ1-{k}{b} + scalar" for k, b in cfgs]:
        print(f"{m:28s}" + "".join(f"   {mean((m, B)):.4f} [{10 * math.log10(mean(('scalar', B)) / mean((m, B))):+5.2f}]"
                                    for B in RATES))

elif mode == "rvq":
    """universal residual VQ on larger blocks of sorted normalized z (calib train / calib holdout):
    MSE per dim vs rate, against single-stage PQ ladders and the Gaussian bound 2^(-2R)"""
    tr, ho = [], []
    for li in range(L):
        for sids, dst, cap in ((CAL_TRAIN, tr, 40000), (CAL_HOLD, ho, 4000)):
            Y, grp, G, _ = load("calib", li, sids)
            u, sd, n = stats(Y, grp, G)
            z, _, _ = sorted_z(u, sd, grp)
            z = z[n[grp] >= MIN_N]
            dst.append(z[torch.randperm(z.shape[0], device=dev)[:cap]].half())
    tr, ho = torch.cat(tr), torch.cat(ho)
    cfgs = [(16, [8, 8]), (16, [12, 12]), (32, [8, 8, 8, 8]), (32, [12, 12]), (32, [16, 16]), (32, [12, 12, 12]),
            (64, [16, 16, 16, 16]), (16, [16, 8])]
    for d, stages in cfgs:
        Xt = tr.view(-1, d)
        X = Xt[torch.randint(0, Xt.shape[0], (min(Xt.shape[0], 2_000_000),), device=dev)].float()
        Xh = ho.view(-1, d).float()
        Rt, Rh = X.clone(), Xh.clone()
        out = []
        for b in stages:
            C = kmeans(Rt, 1 << b, 15 if b <= 12 else 8)
            i, _ = assign(Rt, C); Rt -= C[i]
            i, _ = assign(Rh, C); Rh -= C[i]
            out.append(float((Rh ** 2).mean()))
        R = sum(stages) / d
        log(f"RVQ d={d:2d} stages={stages}: rate {R:.3f} b/dim  D/dim per stage {[round(x, 4) for x in out]}  "
            f"final {10 * math.log10(out[-1]):6.2f} dB  (Gaussian bound {10 * math.log10(2 ** (-2 * R)):6.2f} dB)")
        del X, Rt

elif mode == "diag":
    """does head-specific training help? 8-d blocks in natural PCA order (z normalized), 2^8 codewords:
    per-(layer, head, block) trained codebook vs the universal d=8 b=8 codebook; holdout = dev"""
    pq = torch.load(f"{SC}/pq_{which}.pt")
    U = pq["books"][8][8].to(dev).float()
    nb = HD // 8
    acc = torch.zeros(3, nb, device=dev)
    cnt = 0
    for li in range(L):
        Y, grp, G, hh = load("calib", li, CAL_TRAIN)
        u, sd, n = stats(Y, grp, G)
        z = u / sd[grp]
        hv = hh[grp]
        Yd, grpd, Gd, hhd = load("dev", li)
        ud, sdd, nd = stats(Yd, grpd, Gd)
        zd = ud / sdd[grpd]
        hvd = hhd[grpd]
        for h in range(H):
            zt = z[hv == h]
            ze = zd[hvd == h]
            if ze.shape[0] < 256 or zt.shape[0] < 4096:
                continue
            for j in range(nb):
                C = kmeans(zt[:, 8 * j:8 * j + 8].contiguous(), 256, 12)
                x = ze[:, 8 * j:8 * j + 8].contiguous()
                acc[0, j] += assign(x, C)[1].mean() / 8
                acc[1, j] += assign(x, U)[1].mean() / 8
                acc[2, j] += (x * x).mean()
            cnt += 1
        if li % 6 == 5:
            log("layer", li)
    acc /= cnt
    print(f"\n== {which.upper()} per-head vs universal 8-d 2^8 codebooks (z-space MSE/dim on dev, {cnt} heads)")
    for j in range(nb):
        print(f"   block {j:2d} (dims {8 * j:3d}-{8 * j + 7:3d}): head-trained {acc[0, j]:.4f}  universal {acc[1, j]:.4f}"
              f"  gain {10 * math.log10(acc[1, j] / acc[0, j]):+5.2f} dB   (E z^2 {acc[2, j]:.3f})")

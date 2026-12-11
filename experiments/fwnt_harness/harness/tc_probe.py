"""How many bits would transform coding save over the current codec (Hadamard + uniform Lloyd-Max)?

Fits, on calibration prompts, per (layer, KV head):
  K: mean and covariance of pre-RoPE keys; attention-aware metric W_k = diag(query pair energy), since a key
     error dk changes logits by q^T R dk and RoPE averages each (d, d+64) pair to its energy;
  V: mean and covariance of values; metric W_v = sum over the group's query heads of W_o,h^T W_o,h.
Then quantizes keys / values of other prompts at the same average bits with
  had : current codec (mean removed, randomized Hadamard, same Lloyd-Max bits on every coordinate)
  tcp : plain PCA + greedy bit allocation (reverse water-filling with Lloyd-Max distortions)
  tcw : PCA in the metric-whitened space + greedy bit allocation
and reports the distortion in the metric, relative to the metric energy of (x - mean).

  .venv/bin/python -m harness.tc_probe --n-fit 16 --n-eval 4
"""

import argparse
import math

import torch

from harness.common import build_input_ids, load_model, prefill, read_jsonl


class _Win:
    query_window = 128


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def lloyd_max(b, iters=300):
    """Levels of the b-bit Lloyd-Max quantizer for N(0, 1) and its MSE."""
    n = 1 << b
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    lv = [(-3 + 6 * (i + 0.5) / n) for i in range(n)]
    for _ in range(iters):
        th = [-math.inf] + [(lv[i] + lv[i + 1]) / 2 for i in range(n - 1)] + [math.inf]
        new = []
        for i in range(n):
            a, c = th[i], th[i + 1]
            pa = 0.0 if a == -math.inf else phi(a)
            pc = 0.0 if c == math.inf else phi(c)
            pr = (1.0 if c == math.inf else Phi(c)) - (0.0 if a == -math.inf else Phi(a))
            new.append((pa - pc) / max(pr, 1e-300))
        lv = new
    # MSE by numerical integration
    xs = torch.linspace(-8, 8, 200001, dtype=torch.float64)
    pdf = torch.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi)
    t = torch.tensor(lv, dtype=torch.float64)
    q = t[torch.bucketize(xs, (t[1:] + t[:-1]) / 2)]
    mse = float(((xs - q) ** 2 * pdf).sum() * (xs[1] - xs[0]))
    return torch.tensor(lv, dtype=torch.float32), mse


LM = {b: lloyd_max(b) for b in range(1, 9)}
EPS = {0: 1.0, **{b: LM[b][1] for b in LM}}


def allocate(lam, avg_bits, max_bits=8):
    """Greedy integer bit allocation minimising sum lam_i * eps(b_i) with sum b_i = avg_bits * D."""
    import heapq
    D = lam.numel()
    b = [0] * D
    lam = lam.tolist()
    heap = [(-lam[i] * (EPS[0] - EPS[1]), i) for i in range(D)]
    heapq.heapify(heap)
    for _ in range(int(round(avg_bits * D))):
        _, i = heapq.heappop(heap)
        b[i] += 1
        if b[i] < max_bits:
            heapq.heappush(heap, (-lam[i] * (EPS[b[i]] - EPS[b[i] + 1]), i))
    return torch.tensor(b)


def quant_lm(z, bits):
    """Quantize unit-scale z [N, d] with `bits` per column (tensor [d]); 0 bits -> 0."""
    out = torch.zeros_like(z)
    for bb in bits.unique().tolist():
        if bb == 0:
            continue
        cols = (bits == bb).nonzero().flatten()
        lv = LM[bb][0].to(z.device)
        th = (lv[1:] + lv[:-1]) / 2
        out[:, cols] = lv[torch.bucketize(z[:, cols].contiguous(), th)]
    return out


def code_tc(y, lam, bits):
    """y [N, D] in the transform basis, lam [D] variances, bits [D] -> reconstruction (per-vector LS scale)."""
    sd = lam.clamp_min(1e-12).sqrt()
    s = (y.pow(2).sum(1) / lam.sum()).sqrt().clamp_min(1e-12)
    q = quant_lm(y / (s[:, None] * sd), bits) * sd
    s2 = (y * q).sum(1) / q.pow(2).sum(1).clamp_min(1e-12)
    return s2[:, None] * q


def hadamard(d, dev):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / math.sqrt(d)
    g = torch.Generator().manual_seed(0)
    signs = torch.randint(0, 2, (d,), generator=g).double() * 2 - 1
    return (signs[:, None] * h).float().to(dev)


def code_had(x, bits, Hm):
    y = x @ Hm
    s = (y.norm(dim=1) / math.sqrt(y.shape[1])).clamp_min(1e-12)
    q = quant_lm(y / s[:, None], torch.full((y.shape[1],), bits))
    s2 = (y * q).sum(1) / q.pow(2).sum(1).clamp_min(1e-12)
    return (s2[:, None] * q) @ Hm.T


def sym_sqrt(M):
    e, U = torch.linalg.eigh(M)
    return (U * e.clamp_min(0).sqrt()) @ U.T


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/calib/dev.jsonl")
    p.add_argument("--n-fit", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=4)
    p.add_argument("--tokens", type=int, default=512, help="eval tokens per prompt and layer")
    p.add_argument("--bits", default="1,1.5,2,2.5,3")
    p.add_argument("--layers", default="", help="comma list of layers to evaluate (default: every 5th)")
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--save", default="", help="save fitted stats (mu, cov, metrics) to this path")
    p.add_argument("--joint", default="", help="comma list of layers on which to also test joint cross-head PCA (tcj)")
    a = p.parse_args()
    rows = read_jsonl(a.data)
    model, tok = load_model(a.model, a.gpu_mem or None)
    m, cfg = model.model, model.config
    L, Hkv, Hq, D = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim
    G = Hq // Hkv
    dev = torch.device("cuda")
    f64 = dict(dtype=torch.float64, device=dev)
    n = torch.zeros(L, **f64)
    sk, sv = torch.zeros(L, Hkv, D, **f64), torch.zeros(L, Hkv, D, **f64)
    ckk, cvv = torch.zeros(L, Hkv, D, D, **f64), torch.zeros(L, Hkv, D, D, **f64)
    qe = torch.zeros(L, Hkv, D // 2, **f64)
    jl = [int(x) for x in a.joint.split(",")] if a.joint else []
    cj = {(kind, l): torch.zeros(Hkv * D, Hkv * D, **f64) for kind in "KV" for l in jl}  # joint (cross-head) second moments

    def keys_values(ids):
        S = ids.shape[1]
        kv, queries, _, _ = prefill(model, ids, _Win())
        cos, sin = m.rotary_emb(kv[0][0], torch.arange(S, device=kv[0][0].device).view(1, -1))
        c, s = cos[0].float().to(dev), sin[0].float().to(dev)
        for l in range(L):  # one layer at a time (fp32 copies of all layers do not fit next to the model)
            k = kv[l][0][0].float().to(dev)[:, 1:]
            v = kv[l][1][0].float().to(dev)[:, 1:]
            kpre = k * c[1:] - rot_half(k) * s[1:]
            q = queries[l][0].float().to(dev)  # [Hq, W, D] post-RoPE; pair energy is RoPE-invariant
            pe = (q[..., : D // 2] ** 2 + q[..., D // 2:] ** 2).mean(1).view(Hkv, G, D // 2).mean(1)
            yield kpre, v, pe
            del k, v, kpre

    for i, r in enumerate(rows[: a.n_fit]):
        ids = build_input_ids(tok, r["prompt"])
        for l, (kpre, v, pe) in enumerate(keys_values(ids)):
            n[l] += kpre.shape[1]
            sk[l] += kpre.sum(1).double()
            sv[l] += v.sum(1).double()
            ckk[l] += torch.einsum("hsd,hse->hde", kpre.double(), kpre.double())
            cvv[l] += torch.einsum("hsd,hse->hde", v.double(), v.double())
            qe[l] += pe.double() / a.n_fit
            if l in jl:
                for kind, X in (("K", kpre), ("V", v)):
                    Xj = X.permute(1, 0, 2).reshape(X.shape[1], -1).double()
                    cj[kind, l] += Xj.T @ Xj
        print(f"fit [{i + 1}/{a.n_fit}] S={ids.shape[1]}", flush=True)
        torch.cuda.empty_cache()
    mu_k, mu_v = sk / n[:, None, None], sv / n[:, None, None]
    Ck = ckk / n[:, None, None, None] - mu_k[..., :, None] * mu_k[..., None, :]
    Cv = cvv / n[:, None, None, None] - mu_v[..., :, None] * mu_v[..., None, :]
    wk = torch.cat([qe, qe], -1) / 2  # [L, Hkv, D] per-dim weight (pair energy split over the pair)
    def o_proj_weight(l):
        w = m.layers[l].self_attn.o_proj.weight
        if w.device.type != "meta":
            return w.detach()
        # offloaded layer: read the checkpoint directly
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        import glob
        import os
        name = f"model.layers.{l}.self_attn.o_proj.weight"
        for f in sorted(glob.glob(os.path.join(snapshot_download(a.model, local_files_only=True), "*.safetensors"))):
            with safe_open(f, framework="pt") as sf:
                if name in sf.keys():
                    return sf.get_tensor(name)
        raise KeyError(name)

    Wo = []
    for l in range(L):
        w = o_proj_weight(l).double().to(dev)  # [hidden, Hq*D]
        Ms = []
        for g in range(Hkv):
            M = torch.zeros(D, D, **f64)
            for h in range(g * G, (g + 1) * G):
                Wh = w[:, h * D:(h + 1) * D]
                M += Wh.T @ Wh
            Ms.append(M)
        Wo.append(torch.stack(Ms))
    Wv = torch.stack(Wo)  # [L, Hkv, D, D]
    if a.save:
        torch.save({"model": a.model, "mu_k": mu_k.float().cpu(), "mu_v": mu_v.float().cpu(), "Ck": Ck.float().cpu(),
                    "Cv": Cv.float().cpu(), "wk": wk.float().cpu(), "Wv": Wv.float().cpu()}, a.save)
        print("saved", a.save)

    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(0, L, 5))
    bits_list = [float(b) for b in a.bits.split(",")]
    Hm = hadamard(D, dev)
    g = torch.Generator(device="cpu").manual_seed(1)
    bases = {}
    for kind, C in (("K", Ck), ("V", Cv)):
        for l in layers:
            for h in range(Hkv):
                A = torch.diag(wk[l, h].sqrt()) if kind == "K" else sym_sqrt(Wv[l, h])
                ew, Uw = torch.linalg.eigh(A @ C[l, h] @ A)
                ep, Up = torch.linalg.eigh(C[l, h])
                ew, ep = ew.clamp_min(0).float(), ep.clamp_min(0).float()
                bases[kind, l, h] = dict(A=A.float(), Uw=Uw.float(), ew=ew, Up=Up.float(), ep=ep,
                                         bw={B: allocate(ew.cpu(), B) for B in bits_list},
                                         bp={B: allocate(ep.cpu(), B) for B in bits_list})
    for kind, C in (("K", Ck), ("V", Cv)):  # joint cross-head bases (KVTC-style, in the same metric)
        mu = mu_k if kind == "K" else mu_v
        for l in jl:
            if (kind, l, 0) not in bases:
                for h in range(Hkv):
                    A = torch.diag(wk[l, h].sqrt()) if kind == "K" else sym_sqrt(Wv[l, h])
                    ew, Uw = torch.linalg.eigh(A @ C[l, h] @ A)
                    ew = ew.clamp_min(0).float()
                    bases[kind, l, h] = dict(A=A.float(), Uw=Uw.float(), ew=ew, bw={B: allocate(ew.cpu(), B) for B in bits_list})
            Aj = torch.block_diag(*[bases[kind, l, h]["A"].double() for h in range(Hkv)])
            mj = mu[l].reshape(-1)
            Cj = cj[kind, l] / n[l] - mj[:, None] * mj[None, :]
            ej, Uj = torch.linalg.eigh(Aj @ Cj @ Aj)
            ej = ej.clamp_min(0).float()
            bases[kind, l, "J"] = dict(A=Aj.float(), U=Uj.float(), e=ej, b={B: allocate(ej.cpu(), B) for B in bits_list})
    res = {}  # (kind, method, bits) -> [num, den]
    for i, r in enumerate(rows[a.n_fit: a.n_fit + a.n_eval]):
        ids = build_input_ids(tok, r["prompt"])
        for l, (kpre, v, _) in enumerate(keys_values(ids)):
            if l not in layers and l not in jl:
                continue
            idx = torch.randperm(kpre.shape[1], generator=g)[: a.tokens].to(dev)
            if l in jl:
                for kind, X, mu in (("K", kpre, mu_k), ("V", v, mu_v)):
                    bj = bases[kind, l, "J"]
                    xj = (X[:, idx] - mu[l].float()[:, None]).permute(1, 0, 2).reshape(idx.numel(), -1)
                    xmj = xj @ bj["A"]
                    den = xmj.pow(2).sum().item()
                    for B in bits_list:
                        rj = code_tc(xmj @ bj["U"], bj["e"], bj["b"][B]) @ bj["U"].T
                        rh = torch.cat([code_tc(xmj[:, h * D:(h + 1) * D] @ bases[kind, l, h]["Uw"], bases[kind, l, h]["ew"],
                                                bases[kind, l, h]["bw"][B]) @ bases[kind, l, h]["Uw"].T for h in range(Hkv)], 1)
                        for meth, xr in (("tcj", rj), ("tcwJ", rh)):
                            acc = res.setdefault((kind, meth, B), [0.0, 0.0])
                            acc[0] += (xr - xmj).pow(2).sum().item()
                            acc[1] += den
            if l not in layers:
                continue
            for kind, X, mu in (("K", kpre, mu_k), ("V", v, mu_v)):
                for h in range(Hkv):
                    bs = bases[kind, l, h]
                    A, Uw, ew, Up, ep = bs["A"], bs["Uw"], bs["ew"], bs["Up"], bs["ep"]
                    x = X[h, idx] - mu[l, h].float()
                    xm = x @ A  # metric space (A symmetric)
                    den = xm.pow(2).sum().item()
                    for B in bits_list:
                        rec = {}
                        if B == int(B):
                            rec["had"] = code_had(x, int(B), Hm) @ A
                        rec["tcp"] = (code_tc(x @ Up, ep, bs["bp"][B]) @ Up.T) @ A
                        rec["tcw"] = code_tc(xm @ Uw, ew, bs["bw"][B]) @ Uw.T
                        for meth, xr in rec.items():
                            acc = res.setdefault((kind, meth, B), [0.0, 0.0])
                            acc[0] += (xr - xm).pow(2).sum().item()
                            acc[1] += den
        print(f"eval [{i + 1}/{a.n_eval}] S={ids.shape[1]}", flush=True)
        torch.cuda.empty_cache()
    print("\nRelative distortion in the attention-aware metric (lower is better); layers", layers)
    meths = ("had", "tcp", "tcw") + (("tcwJ", "tcj") if jl else ())
    print(f"{'kind':<5}{'bits':>6}" + "".join(f"{mm:>10}" for mm in meths), f"(tcwJ/tcj: layers {jl})" if jl else "")
    for kind in ("K", "V"):
        for B in bits_list:
            row = f"{kind:<5}{B:>6}"
            for meth in meths:
                acc = res.get((kind, meth, B))
                row += f"{acc[0] / acc[1]:>10.4f}" if acc else f"{'-':>10}"
            print(row)


if __name__ == "__main__":
    main()

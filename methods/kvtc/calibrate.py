"""KVTC calibration for Qwen3-8B -> methods/kvtc/assets.pt (<= 100 MiB).
usage: python -m methods.kvtc.calibrate [--rmax 512] [--max-rows 60000]
Calibration data = RULER (seed 100) + LongBench (seed 100) prompts, NOT the seeds used in evaluation."""
import argparse
import os
import random

import torch

from framework.data_loader import dataset_adapters, kv_loader
from methods.kvtc.kvtc import GROUP, RECENT, SINK, _rope

BUDGETS = {"a0.5": 0.5, "a0.75": 0.75, "a1.0": 1.0, "a1.25": 1.25, "a1.5": 1.5, "a1.75": 1.75, "a2.0": 2.0, "a2.5": 2.5, "a3.0": 3.0}
BITS = (0, 1, 2, 4, 8)


def group_distortion(Dm):          # Dm [n, r] -> [G, len(BITS)] total squared error per group & bit option
    n, r = Dm.shape
    G = r // GROUP
    out = torch.zeros(G, len(BITS))
    for g in range(G):
        blk = Dm[:, g * GROUP:(g + 1) * GROUP]
        lo, hi = blk.min(), blk.max()
        for j, b in enumerate(BITS):
            if b == 0:
                out[g, j] = (blk ** 2).sum().cpu()
                continue
            lv = (1 << b) - 1
            sc = ((hi - lo) / lv).clamp_min(1e-8)
            q = ((blk - lo) / sc).round().clamp(0, lv) * sc + lo
            out[g, j] = ((blk - q) ** 2).sum().cpu()
    return out


def allocate(dist, units):         # knapsack DP: minimise sum distortion s.t. sum(bits) <= units (unit = 1 bit * GROUP coords)
    G = dist.shape[0]
    INF = float("inf")
    best = torch.full((G + 1, units + 1), INF)
    best[0, :] = 0
    choice = torch.zeros(G, units + 1, dtype=torch.long)
    for g in range(G):
        for u in range(units + 1):
            for j, b in enumerate(BITS):
                if b <= u and best[g, u - b] + dist[g, j] < best[g + 1, u]:
                    best[g + 1, u] = best[g, u - b] + dist[g, j]
                    choice[g, u] = j
    u = int(torch.argmin(best[G]))
    bits = [0] * G
    for g in range(G - 1, -1, -1):
        j = int(choice[g, u])
        bits[g] = BITS[j]
        u -= BITS[j]
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmax", type=int, default=512)
    ap.add_argument("--max-rows", type=int, default=60000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "assets.pt"))
    a = ap.parse_args()
    model, tok = kv_loader.load_model()
    os.environ.setdefault("MAX_TOK", "8000")
    items = (dataset_adapters.ruler_items(lengths=[4096], per_task=1, seed=100, tok=tok)
             + dataset_adapters.longbench_items(per_task=1, seed=100, tok=tok))
    print("calibration prompts:", len(items), flush=True)
    L = model.config.num_hidden_layers
    pool = {"k": [[] for _ in range(L)], "v": [[] for _ in range(L)]}
    for it in items:
        ids = kv_loader.build_input_ids(tok, it["prompt"])
        d = kv_loader.collect_kv(model, ids, 64)
        for l, (k, v) in enumerate(d["kv"]):
            T = k.shape[2]
            lo, hi = SINK, T - RECENT
            if hi <= lo:
                continue
            kk = _rope(k[0].float(), -1)[:, lo:hi].permute(1, 0, 2).reshape(hi - lo, -1)
            vv = v[0, :, lo:hi].float().permute(1, 0, 2).reshape(hi - lo, -1)
            pool["k"][l].append(kk.half().cpu())
            pool["v"][l].append(vv.half().cpu())
        del d
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()
    dev = "cuda"
    A = {"V_k": [], "V_v": [], "mu_k": [], "mu_v": [], "bits_k": {b: [] for b in BUDGETS}, "bits_v": {b: [] for b in BUDGETS},
         "meta": {"rmax": a.rmax, "group": GROUP, "bits": BITS, "n_prompts": len(items)}}
    rng = random.Random(0)
    for which in ("k", "v"):
        for l in range(L):
            X = torch.cat(pool[which][l], 0)
            if X.shape[0] > a.max_rows:
                idx = torch.tensor(sorted(rng.sample(range(X.shape[0]), a.max_rows)))
                X = X[idx]
            X = X.to(dev).float()
            mu = X.mean(0)
            Xc = X - mu
            cov = (Xc.t() @ Xc) / Xc.shape[0]
            ev, evec = torch.linalg.eigh(cov)
            order = ev.argsort(descending=True)
            Vb = evec[:, order][:, :a.rmax].contiguous()
            Dm = Xc @ Vb
            dist = group_distortion(Dm)
            for name, avg in BUDGETS.items():
                units = int(round(avg * 1024 / GROUP))      # bits-per-coordinate budget over the ORIGINAL 1024 dims
                A["bits_" + which][name].append(allocate(dist, units))
            A["V_" + which].append(Vb.half().cpu())
            A["mu_" + which].append(mu.half().cpu())
            frac = float(ev[order][:a.rmax].sum() / ev.sum())
            print(f"{which} layer {l:2d}: rows={X.shape[0]} energy(r={a.rmax})={frac:.4f} "
                  f"a1.0 bits={A['bits_' + which]['a1.0'][-1][:12]}...", flush=True)
            del X, Xc, cov, Dm
        pool[which] = None
    torch.save(A, a.out)
    print("saved", a.out, os.path.getsize(a.out) / 2**20, "MiB")


if __name__ == "__main__":
    main()

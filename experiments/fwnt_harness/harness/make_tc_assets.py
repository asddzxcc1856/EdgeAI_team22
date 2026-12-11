"""Turn the calibration statistics saved by harness.tc_probe (--save) into assets.pt for transform coding.

Per (layer, KV head):
  mu_k, mu_v          means of pre-RoPE keys / values
  tc_Fk, tc_lk        forward transform F = A U and variances lambda for keys, where A = diag(sqrt(w)),
                      w = query pair energy per dim (+ a small floor), and A C A = U diag(lambda) U^T
  tc_Fv, tc_lv        same for values with A = (sum_h W_o,h^T W_o,h)^(1/2) (+ floor)
compress.py codes y = (x - mu) @ F with per-coordinate Lloyd-Max bits allocated from lambda, and inverts
with F^-1 (computed in __init__).

  .venv/bin/python -m harness.make_tc_assets --stats runs/tc_stats_8b.pt --model Qwen/Qwen3-8B --out assets.pt
"""

import argparse

import torch


def sym_sqrt(M):
    e, U = torch.linalg.eigh(M)
    return (U * e.clamp_min(0).sqrt()) @ U.T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--hidden-size", type=int, required=True)
    p.add_argument("--floor", type=float, default=0.02, help="metric floor, as a share of its mean eigenvalue")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    st = torch.load(a.stats, map_location="cpu")
    mu_k, mu_v = st["mu_k"].double(), st["mu_v"].double()
    Ck, Cv, wk, Wv = st["Ck"].double(), st["Cv"].double(), st["wk"].double(), st["Wv"].double()
    L, H, D = mu_k.shape
    Fk, lk, Fv, lv = (torch.zeros(L, H, D, D, dtype=torch.float64), torch.zeros(L, H, D, dtype=torch.float64),
                      torch.zeros(L, H, D, D, dtype=torch.float64), torch.zeros(L, H, D, dtype=torch.float64))
    for l in range(L):
        for h in range(H):
            w = wk[l, h]
            A = torch.diag((w + a.floor * w.mean()).sqrt())
            e, U = torch.linalg.eigh(A @ Ck[l, h] @ A)
            Fk[l, h], lk[l, h] = A @ U, e.clamp_min(0)
            M = Wv[l, h]
            M = M + a.floor * torch.diagonal(M).mean() * torch.eye(D, dtype=torch.float64)
            A = sym_sqrt(M)
            e, U = torch.linalg.eigh(A @ Cv[l, h] @ A)
            Fv[l, h], lv[l, h] = A @ U, e.clamp_min(0)
    out = {"model": a.model, "hidden_size": a.hidden_size, "mu_k": mu_k.half(), "mu_v": mu_v.half(),
           "tc_Fk": Fk.float(), "tc_lk": lk.float(), "tc_Fv": Fv.float(), "tc_lv": lv.float()}
    torch.save(out, a.out)
    size = sum(t.numel() * t.element_size() for t in out.values() if torch.is_tensor(t))
    print(f"saved {a.out}: {size / 2 ** 20:.1f} MiB")


if __name__ == "__main__":
    main()

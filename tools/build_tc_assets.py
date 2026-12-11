"""calib/stats.pt -> assets.pt for methods/tc (per-(layer, head) transform y = F (x - mu)).

usage: python tools/build_tc_assets.py STATS OUT [kmetric: q|none] [vmetric: wo|none]
K: PCA of pre-RoPE K in the metric diag(w), w = query energy per RoPE pair (pair-averaged, rotation invariant).
V: PCA of V in the metric W_o^T W_o (sum over the 4 query heads of the group).
"""
import sys

import torch

st = torch.load(sys.argv[1])
out = sys.argv[2]
kmet = sys.argv[3] if len(sys.argv) > 3 else "q"
vmet = sys.argv[4] if len(sys.argv) > 4 else "wo"
n = st["n"]
HD = 128


def pca(S1, S2, W):
    """S1 [L,H,D], S2 [L,H,D,D] sums; W [L,H,D,D] metric sqrt (symmetric) -> F, mu"""
    mu = S1 / n
    C = S2 / n - mu[..., None] * mu[..., None, :]
    Cz = W @ C @ W
    ev, U = torch.linalg.eigh(Cz)                 # ascending
    U = U.flip(-1)
    F = U.transpose(-1, -2) @ W
    return F, mu, ev.flip(-1)


L, H = st["SK"].shape[:2]
eye = torch.eye(HD, dtype=torch.float64).expand(L, H, HD, HD)
if kmet == "q":
    q2 = st["SQ2"] / (n * 4)
    w = (q2[..., :HD // 2] + q2[..., HD // 2:]) / 2
    w = torch.cat([w, w], -1)
    Wk = torch.diag_embed(w.sqrt())
else:
    Wk = eye
if vmet == "wo":
    e, Q = torch.linalg.eigh(st["WTW"])
    Wv = Q @ torch.diag_embed(e.clamp_min(1e-12).sqrt()) @ Q.transpose(-1, -2)
else:
    Wv = eye
Fk, mk, ek = pca(st["SK"], st["SKK"], Wk)
Fv, mv, evv = pca(st["SV"], st["SVV"], Wv)
for nm, e in (("K", ek), ("V", evv)):
    r = e / e.sum(-1, keepdim=True)
    print(nm, "energy in top 8/16/32/64 comps (mean over heads):",
          [round(float(r[..., :k].sum(-1).mean()), 3) for k in (8, 16, 32, 64)])
torch.save({"Fk": Fk.float(), "mk": mk.float(), "Fv": Fv.float(), "mv": mv.float(),
            "meta": f"kmetric={kmet} vmetric={vmet} n={n}"}, out)
print("saved", out)

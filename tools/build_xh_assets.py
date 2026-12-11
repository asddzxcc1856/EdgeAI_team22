"""calib/stats_crosshead.pt (+ calib/stats.pt for query energy / W_o metric) -> assets for methods/xh.

Per layer, cross-head (8 heads x 128 = 1024-d) PCA of pre-RoPE K in the metric diag(w) (w = query energy per RoPE
pair, per head) and of V in the block-diagonal metric W_o^T W_o; top R components kept (fp16 bases).
Stored: Uk [36, R, 1024] (y = Uk @ (sqrt(w) * (k - mk))), wk [36, 1024], mk; Uv [36, R, 1024], Mv [36, 8, 128, 128]
(sqrt metric blocks), Mvi (inverse sqrt blocks), mv.   usage: python tools/build_xh_assets.py OUT [R]
"""
import sys

import torch

out = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 512
x = torch.load("calib/stats_crosshead.pt")
st = torch.load("calib/stats.pt")
n = x["n"]
L, D = x["SK"].shape
H, HD = 8, 128

q2 = st["SQ2"] / (st["n"] * 4)                                    # [L, 8, 128]
w = (q2[..., :HD // 2] + q2[..., HD // 2:]) / 2
w = torch.cat([w, w], -1).reshape(L, D)                           # [L, 1024]
e, Q = torch.linalg.eigh(st["WTW"])                               # [L, 8, 128, 128]
Mv = Q @ torch.diag_embed(e.clamp_min(1e-12).sqrt()) @ Q.transpose(-1, -2)
Mvi = Q @ torch.diag_embed(e.clamp_min(1e-12).rsqrt()) @ Q.transpose(-1, -2)


def blockdiag(B):                                                 # [8, 128, 128] -> [1024, 1024]
    return torch.block_diag(*B)


Uk, Uv, ek_all, ev_all = [], [], [], []
mk = x["SK"] / n
mv = x["SV"] / n
for li in range(L):
    Ck = x["SKK"][li] / n - mk[li][:, None] * mk[li][None]
    sw = w[li].sqrt()
    Cz = sw[:, None] * Ck * sw[None]
    ev, U = torch.linalg.eigh(Cz)
    Uk.append(U.flip(-1)[:, :R].T)
    ek_all.append(ev.flip(-1))
    Cv = x["SVV"][li] / n - mv[li][:, None] * mv[li][None]
    M = blockdiag(Mv[li])
    Cz = M @ Cv @ M
    ev, U = torch.linalg.eigh(Cz)
    Uv.append(U.flip(-1)[:, :R].T)
    ev_all.append(ev.flip(-1))
for nm, e in (("K", torch.stack(ek_all)), ("V", torch.stack(ev_all))):
    r = e / e.sum(-1, keepdim=True)
    print(nm, "energy in top 64/128/256/512 of 1024:", [round(float(r[:, :k].sum(-1).mean()), 4) for k in (64, 128, 256, 512)])
torch.save({"Uk": torch.stack(Uk).half(), "wk": w.float(), "mk": mk.float(),
            "Uv": torch.stack(Uv).half(), "Mv": Mv.half(), "mv": mv.float(),
            "meta": f"crosshead R={R} n={n}"}, out)
import os
print("saved", out, os.path.getsize(out) / 2 ** 20, "MiB")

"""Predictor assets for methods/tcp: per layer, a rank-R + diagonal model of the joint (K heads 0..7, V heads 0..7)
2048-d covariance in tc's per-head y-space (y = F (x - mu), methods/tc/assets.pt), on the correlation scale:
  C = diag(d) (U diag(ev) U^T + diag(psi)) diag(d),  psi = 1 - rowsum(U^2 ev)  (exact diagonal)
Stored: d [36, 2048] fp32, U [36, 2048, R] fp16 (columns by decreasing ev), ev [36, R] fp32. psi is recomputed at load.
Input: scratch_pc/calib_cov.pt (tools/pc_calib.py; tokens kept by >= 1 head at KEEP 0.22).
Worker script job: --method script:tools/build_pc_assets.py --script-args "OUT.pt 384 u" --out /dev/null
"""
import sys
import torch

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
out, R = argv[1], int(argv[2])
covset = argv[3] if len(argv) > 3 else "u"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cal = torch.load(f"{ROOT}/scratch_pc/calib_cov.pt")
a = torch.load(f"{ROOT}/methods/tc/assets.pt", map_location=dev)
Ds, Us, Es = [], [], []
for li in range(36):
    Bm = torch.block_diag(*a["Fk"][li].double(), *a["Fv"][li].double())
    Cy = Bm @ cal[f"cov_{covset}"][li].to(dev).double() @ Bm.T
    d = Cy.diagonal().clamp_min(1e-12).sqrt()
    ev, U = torch.linalg.eigh(Cy / d[:, None] / d[None])
    Ds.append(d.float().cpu())
    Us.append(U[:, -R:].flip(1).half().cpu())
    Es.append(ev[-R:].flip(0).float().cpu())
    print(li, f"top-{R} explains {float(ev[-R:].sum() / ev.sum()):.3f} of normalized trace", flush=True)
torch.save({"d": torch.stack(Ds), "U": torch.stack(Us), "ev": torch.stack(Es), "R": R, "covset": covset}, out)
print("saved", out)

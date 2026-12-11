"""Coding-gain comparison: per-head (128-d) vs per-layer cross-head (1024-d) PCA for pre-RoPE K and V.
Reports water-filling distortion (relative, in the same metric) at equal bit budgets. Worker script job.
usage (queue): --method script:tools/calib_crosshead.py --script-args "calib" --out /dev/null
"""
import json, math, os, random, sys
import torch
argv = globals().get("JOB_ARGV", sys.argv)
out = argv[1]
texts = json.load(open(f"{out}/texts.json"))
rng = random.Random(1)
L, H, HD = 36, 8, 128
ctxs = []
for i in range(8):
    s, n = [], 0
    while n < 12000:
        t = rng.choice(texts); s.append(t); n += len(t) // 4
    ctxs.append("\n\n".join(s))
SK = torch.zeros(L, H * HD, dtype=torch.float64, device="cuda"); SKK = torch.zeros(L, H * HD, H * HD, dtype=torch.float64, device="cuda")
SV = torch.zeros_like(SK); SVV = torch.zeros_like(SKK)
cnt = [0]
def mk(li):
    att = model.model.layers[li].self_attn
    def hk(m, i, o):
        x = o[0, 4:].double().reshape(-1, H * HD); SK[li] += x.sum(0); SKK[li] += x.T @ x
    def hv(m, i, o):
        x = o[0, 4:].double(); SV[li] += x.sum(0); SVV[li] += x.T @ x
    return [att.k_norm.register_forward_hook(hk), att.v_proj.register_forward_hook(hv)]
hooks = [h for li in range(L) for h in mk(li)]
n = 0
try:
    for c in ctxs:
        ids = tok.apply_chat_template([{"role": "user", "content": c}], tokenize=True, add_generation_prompt=False,
                                      enable_thinking=False, return_tensors="pt")
        ids = (ids if torch.is_tensor(ids) else ids["input_ids"])[:, :14000].cuda()
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
        n += ids.shape[1] - 4
finally:
    for h in hooks: h.remove()

def wf(ev, R):
    """water-filling: distortion for total rate R bits over eigenvalues ev (Gaussian R(D))"""
    ev = ev.clamp_min(1e-30)
    lo, hi = 1e-30, float(ev.max())
    for _ in range(200):
        th = math.sqrt(lo * hi) if lo > 0 else hi / 2
        r = (0.5 * torch.log2(ev / th)).clamp_min(0).sum()
        if r > R: lo = th
        else: hi = th
    return float(torch.minimum(ev, torch.tensor(hi, dtype=ev.dtype, device=ev.device)).sum() / ev.sum())

res = {}
for name, S1, S2 in (("K", SK, SKK), ("V", SV, SVV)):
    rows = []
    for li in range(L):
        mu = S1[li] / n; C = S2[li] / n - mu[:, None] * mu[None]
        evx = torch.linalg.eigvalsh(C)                                  # cross-head
        evh = torch.cat([torch.linalg.eigvalsh(C[h*HD:(h+1)*HD, h*HD:(h+1)*HD]) for h in range(H)])
        rows.append([(wf(evh, H * b), wf(evx, H * b)) for b in (64, 96, 128, 192)])
    r = torch.tensor(rows)                                               # [L, 4, 2]
    res[name] = r
    print(name, "mean rel. distortion per-head vs cross-head at 64/96/128/192 bits per head-vector:")
    for j, b in enumerate((64, 96, 128, 192)):
        ph, xh = r[:, j, 0].mean().item(), r[:, j, 1].mean().item()
        print(f"   {b:4d} bits: per-head {ph:.4f}  cross-head {xh:.4f}  gain {10*math.log10(ph/xh):.2f} dB")
torch.save({"n": n, "SK": SK.cpu(), "SKK": SKK.cpu(), "SV": SV.cpu(), "SVV": SVV.cpu()}, f"{out}/stats_crosshead.pt")
print("done", n)

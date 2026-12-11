"""Predictive coding study, step 1: joint second moments of pre-RoPE K and V across the 8 kv-heads of each layer
(2048-d per token: K heads 0..7, then V heads 0..7), on calibration contexts, under tce's selection at KEEP.
Two sets: all tokens, and tokens kept by >= 1 head of the layer ("union"). Worker script job:
  --method script:tools/pc_calib.py --script-args "0.22 16" --out /dev/null
-> scratch_pc/calib_cov.pt {"mean_all","cov_all","mean_u","cov_u": [36, 2048(, 2048)] fp32, "n_all", "n_u"}
"""
import importlib.util, json, os, random, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
OUT = f"{ROOT}/scratch_pc"
os.makedirs(OUT, exist_ok=True)
argv = globals().get("JOB_ARGV", sys.argv)
keep, nctx = float(argv[1]), int(argv[2])
torch.backends.cuda.matmul.allow_tf32 = False

spec = importlib.util.spec_from_file_location("tce_pc_cal", f"{ROOT}/methods/tce/compress.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.KEEP = keep
comp = M.KVCompressor(model, tok)
cap = {}


def enc(getX, which, keep_tc, budget):
    if which == "k":
        cap["mt"] = keep_tc.clone()
    return {}


comp._encode = enc
texts = json.load(open(f"{ROOT}/calib/texts.json"))
rng = random.Random(0)
rng.shuffle(texts)
ctxs, cur, n = [], [], 0
for t in texts:
    cur.append(t); n += len(t) // 4
    if n >= 10000:
        ctxs.append("\n\n".join(cur)); cur, n = [], 0
L = 36
dev = torch.device("cuda")
c0 = torch.cat([comp.mu["k"].reshape(L, -1), comp.mu["v"].reshape(L, -1)], 1)      # [36, 2048] centering guess
S1 = {s: torch.zeros(L, 2048, dtype=torch.float64) for s in ("all", "u")}
S2 = {s: torch.zeros(L, 2048, 2048, dtype=torch.float64) for s in ("all", "u")}
N = {"all": 0, "u": [0] * L}
t0 = time.time()
for ci, text in enumerate(ctxs[:nctx]):
    ids = tok("<|im_start|>user\n" + text, return_tensors="pt")["input_ids"][:, :10000].cuda()
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(L)]
    S = ids.shape[1]
    comp.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
    mt = cap["mt"]
    cos, sin = M._rope_cs(torch.arange(S, device=dev), comp.inv_freq)
    with torch.no_grad():
        for li in range(L):
            Xk = kv[li][0][0].float()
            Xk = Xk * cos - M._rot_half(Xk) * sin
            Z = torch.cat([Xk.permute(1, 0, 2).reshape(S, 1024), kv[li][1][0].float().permute(1, 0, 2).reshape(S, 1024)], 1)
            Z = Z[4:] - c0[li]                                                         # skip sink tokens
            u = mt[li].any(0)[4:]
            Zu = Z[u]
            S1["all"][li] += Z.sum(0).double().cpu()
            S2["all"][li] += (Z.T @ Z).double().cpu()
            S1["u"][li] += Zu.sum(0).double().cpu()
            S2["u"][li] += (Zu.T @ Zu).double().cpu()
            N["u"][li] += int(u.sum())
            del Z, Zu, Xk
    N["all"] += S - 4
    print("ctx", ci, S, f"union frac L18 {N['u'][18] / N['all']:.3f}", f"{time.time() - t0:.0f}s", flush=True)
    del kv, cache
    torch.cuda.empty_cache()

out = {"n_all": N["all"], "n_u": N["u"]}
for s in ("all", "u"):
    n = torch.tensor([N["all"]] * L if s == "all" else N["u"], dtype=torch.float64)
    m = S1[s] / n[:, None]
    C = S2[s] / n[:, None, None] - m[:, :, None] * m[:, None, :]
    out[f"mean_{s}"] = (m + c0.double().cpu()).float()
    out[f"cov_{s}"] = C.float()
torch.save(out, f"{OUT}/calib_cov.pt")
print("saved", f"{time.time() - t0:.0f}s")

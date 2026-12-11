"""Distribution of the normalized transform coefficients that tc quantizes (per K/V and bit depth):
kurtosis, MSE of the Gaussian Lloyd quantizer vs a Lloyd quantizer fit to the data, code entropy.
Worker script job: --method script:tools/coef_stats.py --script-args "methods/tc__k16b160 data/dev.jsonl 4" --out /dev/null
"""
import importlib.util, json, math, os, sys
import torch
from transformers.cache_utils import DynamicCache

argv = globals().get("JOB_ARGV", sys.argv)
mdir, data, nsamp = argv[1], argv[2], int(argv[3])
spec = importlib.util.spec_from_file_location("tc_stats_mod", os.path.join(mdir, "compress.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
comp = M.KVCompressor(model, tok)

rows = [json.loads(l) for l in open(data)]
pick, seen = [], set()
for r in rows:                                   # spread over tasks
    t = r["id"].rsplit("_", 1)[0]
    if t not in seen:
        seen.add(t); pick.append(r)
pick = pick[:nsamp]

coll = {}
cur = {"w": None}
orig_encode = comp._encode
def enc(getX, which, keep_tc, budget):
    cur["w"] = which
    return orig_encode(getX, which, keep_tc, budget)
comp._encode = enc
mids = {id(v): b for b, v in comp.mid.items()}
orig_bucketize = torch.bucketize
def bk(x, bnd, *a, **k):
    b = mids.get(id(bnd))
    if b is not None:
        key = (cur["w"], b)
        lst = coll.setdefault(key, [])
        if sum(t.numel() for t in lst) < 6_000_000:
            idx = torch.randperm(x.numel(), device=x.device)[:500_000]
            lst.append(x.flatten()[idx].float())
    return orig_bucketize(x, bnd, *a, **k)
M.torch.bucketize = bk
try:
    for r in pick:
        ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
        cache = DynamicCache()
        with torch.no_grad():
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(36)]
        comp.compress(kv, None, {"input_ids": ids, "context_length": ids.shape[1], "query_window": 64})
        print("sample", r["id"], ids.shape[1], flush=True)
        del kv, cache
finally:
    M.torch.bucketize = orig_bucketize


def lloyd_fit(x, lv, iters=60):
    lv = lv.clone()
    for _ in range(iters):
        th = (lv[1:] + lv[:-1]) / 2
        i = orig_bucketize(x, th)
        s = torch.zeros_like(lv).index_add_(0, i, x)
        c = torch.zeros_like(lv).index_add_(0, i, torch.ones_like(x))
        lv = torch.where(c > 0, s / c.clamp_min(1), lv)
    th = (lv[1:] + lv[:-1]) / 2
    i = orig_bucketize(x, th)
    return lv, float(((x - lv[i]) ** 2).mean()), i


print(f"{'w':2s} {'b':>2s} {'n':>9s} {'var':>6s} {'kurt':>6s} {'D_gauss':>8s} {'D_fit':>8s} {'dB':>5s} {'H_gauss':>7s} {'H_fit':>6s} {'gain*':>6s}")
for (w, b) in sorted(coll):
    x = torch.cat(coll[(w, b)])
    var = float(x.var()); kurt = float(((x - x.mean()) ** 4).mean() / x.var() ** 2)
    lv, th = comp.lv[b], comp.mid[b]
    i = orig_bucketize(x, th); q = lv[i]
    dg = float(((x - q) ** 2).mean())
    gain = float((x * q).sum() / (q * q).sum())
    def H(ii):
        p = torch.bincount(ii, minlength=1 << b).float(); p = p[p > 0] / p.sum()
        return float(-(p * p.log2()).sum())
    lvf, df, i2 = lloyd_fit(x, lv)
    print(f"{w:2s} {b:2d} {x.numel():9d} {var:6.3f} {kurt:6.2f} {dg:8.4f} {df:8.4f} {10*math.log10(dg/df):5.2f} {H(i):7.3f} {H(i2):6.3f} {gain:6.3f}")
    print("      fit levels:", [round(v, 3) for v in lvf.tolist()][:16])

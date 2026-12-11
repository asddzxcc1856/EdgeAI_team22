"""VQ prototype, step 1: collect the y-space coefficients that tc actually codes (KVzip-kept entries only).
Runs tc's compress (KEEP=0.16, methods/tc/assets.pt) on contexts and taps _encode: for every layer, the kept
pre-RoPE K / V vectors are mapped to y = F (x - mu) and saved (fp16) with their head and sample index.
Worker script job:
  --method script:tools/vq_proto_collect.py --script-args "calib 16 10000" --out /dev/null
  --method script:tools/vq_proto_collect.py --script-args "dev 8 16500" --out /dev/null
Output: scratch_vq/<split>_L<li>.pt = {"k": [N,128] fp16, "v": [N,128] fp16, "h": [N] int8, "s": [N] int16}
"""
import importlib.util, json, os, random, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
OUT = f"{ROOT}/scratch_vq"
os.makedirs(OUT, exist_ok=True)
argv = globals().get("JOB_ARGV", sys.argv)
split, nmax, maxtok = argv[1], int(argv[2]), int(argv[3])

spec = importlib.util.spec_from_file_location("tc_vq_mod", f"{ROOT}/methods/tc/compress.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.KEEP = 0.16
comp = M.KVCompressor(model, tok)

if split == "calib":
    texts = json.load(open(f"{ROOT}/calib/texts.json"))
    rng = random.Random(0)
    rng.shuffle(texts)
    ctxs, cur, n = [], [], 0
    for t in texts:
        cur.append(t); n += len(t) // 4
        if n >= maxtok:
            ctxs.append("\n\n".join(cur)); cur, n = [], 0
    if cur and n > 2000:
        ctxs.append("\n\n".join(cur))
    items = [(f"calib{i}", "<|im_start|>user\n" + c) for i, c in enumerate(ctxs[:nmax])]
else:
    rows = [json.loads(l) for l in open(f"{ROOT}/data/dev.jsonl")]
    pick, seen = [], set()
    for r in rows:
        t = r["task"]
        if t not in seen:
            seen.add(t); pick.append(r)
    items = [(r["id"], r["prompt_text"][:r["q_cut"]]) for r in pick[:nmax]]

L = 36
store = {w: [[] for _ in range(L)] for w in "kv"}
meta_h = [[] for _ in range(L)]
meta_s = [[] for _ in range(L)]
state = {"sid": 0}


def enc(getX, which, keep_tc, budget):
    for li in range(L):
        X = getX(li)                                                               # [8, S, 128] fp32
        Y = torch.matmul(X - comp.mu[which][li][:, None], comp.F[which][li].transpose(1, 2))
        h, t = keep_tc[li].nonzero(as_tuple=True)
        store[which][li].append(Y[h, t].half().cpu())
        if which == "k":
            meta_h[li].append(h.to(torch.int8).cpu())
            meta_s[li].append(torch.full((h.numel(),), state["sid"], dtype=torch.int16))
        del X, Y
    return {"m": None, "s": None, "b": None, "d": None}


comp._encode = enc
info = []
t0 = time.time()
for sid, (name, text) in enumerate(items):
    state["sid"] = sid
    ids = tok(text, return_tensors="pt")["input_ids"][:, :maxtok].cuda()
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(L)]
    comp.compress(kv, None, {"input_ids": ids, "context_length": ids.shape[1], "query_window": 64})
    info.append({"sid": sid, "name": name, "S": int(ids.shape[1]), "kept": comp.last_stats["kept_frac"]})
    print("sample", sid, name, ids.shape[1], comp.last_stats, f"{time.time() - t0:.0f}s", flush=True)
    del kv, cache
    torch.cuda.empty_cache()

for li in range(L):
    torch.save({"k": torch.cat(store["k"][li]), "v": torch.cat(store["v"][li]),
                "h": torch.cat(meta_h[li]), "s": torch.cat(meta_s[li])}, f"{OUT}/{split}_L{li:02d}.pt")
json.dump(info, open(f"{OUT}/{split}_info.json", "w"), indent=1)
print("saved", split, sum(x.shape[0] for x in store["k"][0]), "vectors in layer 0", f"{time.time() - t0:.0f}s")

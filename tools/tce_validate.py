"""y-space distortion vs size: tc (scalar Lloyd + bit packing) vs tce (ECSQ + rANS) on dev samples, same selection.
Worker script job: --method script:tools/tce_validate.py --script-args "3" --out /dev/null
Per config: mean relative MSE in y-space over (layer, head) with >= 16 kept vectors (K and V separately), bytes of the
torch.save'd compressed object, ratio, compress / decompress time.
"""
import importlib.util, io, json, sys, time
import torch
from transformers.cache_utils import DynamicCache

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
argv = globals().get("JOB_ARGV", sys.argv)
nsamp = int(argv[1])
extra = argv[2:]                                  # optional extra tce configs "B:THETA:K_LO"


def load(path, name, **over):
    spec = importlib.util.spec_from_file_location(name, f"{ROOT}/{path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for k, v in over.items():
        setattr(m, k, v)
    return m


CFGS = [("tc_b160", "methods/tc__k16b160/compress.py", {}),
        ("tc_b192", "methods/tc/compress.py", dict(KEEP=0.16, K_BUDGET=192, V_BUDGET=192))]
for B in (96, 128, 144, 160):
    CFGS.append((f"tce_b{B}", "methods/tce/compress.py", dict(K_BUDGET=B, V_BUDGET=B)))
for e in extra:
    B, th, kl = e.split(":")
    CFGS.append((f"tce_b{B}_th{th}_klo{kl}", "methods/tce/compress.py",
                 dict(K_BUDGET=int(B), V_BUDGET=int(B), THETA=float(th), K_LO=int(kl))))

rows = [json.loads(l) for l in open(f"{ROOT}/data/dev.jsonl")]
want = ["ruler_fwe", "lb_hotpotqa_e", "ruler_vt", "lb_qasper_e", "ruler_niah_multikey_2"]
pick = [next(r for r in rows if r["task"] == t) for t in want][:nsamp]

res = {}
inst = {}
for r in pick:
    ids = tok(r["prompt_text"][:r["q_cut"]], return_tensors="pt")["input_ids"].cuda()
    S = ids.shape[1]
    cache = DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(cache.layers[i].keys, cache.layers[i].values) for i in range(36)]
    orig = 36 * 2 * 8 * S * 128 * 2
    print(f"sample {r['id']} S={S}", flush=True)
    for name, path, over in CFGS:
        M = load(path, "m_" + name, **over)
        comp = M.KVCompressor(model, tok)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        t0 = time.time()
        c = comp.compress(kv, None, {"input_ids": ids, "context_length": S, "query_window": 64})
        torch.cuda.synchronize(); t1 = time.time()
        buf = io.BytesIO(); torch.save(c, buf); nb = buf.tell(); buf.seek(0)
        c2 = torch.load(buf, weights_only=False)
        del c
        torch.cuda.synchronize(); t2 = time.time()
        dec = comp.decompress(c2)
        torch.cuda.synchronize(); t3 = time.time()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        # distortion over kept entries (excluding the raw first token), y-space
        masks = [M._zunpack(z, S, ids.device) for z in c2["masks"]]
        keep = torch.zeros_like(masks[0])
        for m in masks:
            keep |= m
        cos, sin = M._rope_cs(torch.arange(S, device=ids.device), comp.inv_freq)
        rel = {"k": [], "v": []}
        for li in range(36):
            order = torch.argsort((~keep[li]).to(torch.int8), dim=-1, stable=True)       # kept positions first
            for wi, w in enumerate("kv"):
                Xo = kv[li][wi][0].float()
                if w == "k":
                    Xo = Xo * cos - M._rot_half(Xo) * sin
                Xd = dec[li][wi][0].float()
                for h in range(8):
                    n = int(keep[li, h].sum())
                    pos = order[h, :n]
                    pos_m = pos >= c2["nraw"]
                    pos = pos[pos_m]
                    if pos.numel() < 16:
                        continue
                    xo = Xo[h, pos]
                    xd = Xd[h, :n][pos_m]
                    if w == "k":
                        xd = xd * cos[pos] - M._rot_half(xd) * sin[pos]
                    F, mu = comp.F[w][li, h], comp.mu[w][li, h]
                    yo, yd = (xo - mu) @ F.T, (xd - mu) @ F.T
                    rel[w].append(float(((yo - yd) ** 2).sum() / ((yo - yo.mean(0)) ** 2).sum()))
        del dec, c2
        e = res.setdefault(name, {"orig": 0, "bytes": 0, "rk": [], "rv": [], "tc": 0.0, "td": 0.0})
        e["orig"] += orig; e["bytes"] += nb; e["rk"] += rel["k"]; e["rv"] += rel["v"]
        e["tc"] += t1 - t0; e["td"] += t3 - t2
        print(f"  {name:22s} ratio {orig / nb:7.2f}  relMSE K {sum(rel['k']) / len(rel['k']):.4f} "
              f"V {sum(rel['v']) / len(rel['v']):.4f}  t_comp {t1 - t0:5.2f}s t_dec {t3 - t2:5.2f}s "
              f"kept {comp.last_stats['kept_frac']}  peak +{peak:.2f} GiB", flush=True)
        del comp, M
        torch.cuda.empty_cache()
    del kv, cache
    torch.cuda.empty_cache()

print(f"\n== pooled over {len(pick)} samples ({torch.cuda.get_device_name()})")
for name, e in res.items():
    print(f"{name:22s} ratio {e['orig'] / e['bytes']:7.2f}  relMSE K {sum(e['rk']) / len(e['rk']):.4f} "
          f"V {sum(e['rv']) / len(e['rv']):.4f}  t_comp {e['tc'] / len(pick):5.2f}s  t_dec {e['td'] / len(pick):5.2f}s")

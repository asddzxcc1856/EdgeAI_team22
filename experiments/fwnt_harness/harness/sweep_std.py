"""Compare several settings of std/compress.py on one prefill per sample (fast; single process).
Final numbers should come from harness.run_eval (two processes); this is for choosing settings.

  .venv/bin/python -m harness.sweep_std --name std1 --modes A1 \
      --cfg "k10_44:keep=0.10,mbits=4:4" --cfg "k05_42:keep=0.05,mbits=4:2"
Attributes: keep, recent, n_sink, rbits, mbits, alpha, pool, use_lzma (default off here).
"""

import argparse
import io
import json
import os
import time

import torch
import torch.nn.functional as F

from harness.common import (Decoder, ModelTrap, _rope, build_input_ids, eos_ids, load_model, load_submission, prefill,
                            read_jsonl, score, validate_layers)

BASE_CACHE = os.path.join("runs", "baseline_cache.json")


def parse_cfg(s):
    name, _, body = s.partition(":")
    attrs = {}
    for kv in filter(None, body.split(",")):
        k, v = kv.split("=", 1)
        if k in ("tc_bits", "rtc_bits"):  # average bits per coordinate, e.g. tc_bits=1.5:2 (stored in eighths)
            attrs[k] = tuple(int(round(float(x) * 8)) for x in v.split(":"))
            continue
        attrs[k] = tuple(int(x) for x in v.split(":")) if k in ("rbits", "mbits", "hbits") else (
            v == "1" if k == "use_lzma" else float(v) if k in ("keep", "alpha", "hi", "tail_w") else int(v))
    return name, attrs


MASK_MODE = "ok"  # "ignore": drop decompress() masks; "repeat": expand them to query heads with repeat (wrong)


@torch.no_grad()
def tf_logits(model, layers, toks, pos0):
    """Teacher-forced logits [T, vocab] for tokens `toks` fed at positions pos0.. on top of a (compressed) cache.
    Same attention as harness.common.Decoder, but all T tokens in one forward (causal among themselves).
    MASK_MODE emulates evaluators that mishandle per-head masks."""
    m, cfg = model.model, model.config
    Hq, Hkv, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    G = Hq // Hkv
    dev = layers[0][0].device
    T = len(toks)
    x = m.embed_tokens(torch.tensor([toks], device=dev))
    cos, sin = m.rotary_emb(x, torch.arange(pos0, pos0 + T, device=dev)[None])
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
    for li, layer in enumerate(m.layers):
        item = layers[li]
        ck, cv = item[0].to(dev, torch.bfloat16), item[1].to(dev, torch.bfloat16)
        Lc = ck.shape[2]
        cm = item[2].to(dev, torch.bool) if len(item) == 3 and item[2] is not None and MASK_MODE != "ignore" \
            else torch.ones(1, Hkv, Lc, dtype=torch.bool, device=dev)
        a = layer.input_layernorm(x)
        at = layer.self_attn
        q = at.q_norm(at.q_proj(a).view(1, T, Hq, D)).transpose(1, 2)
        k = at.k_norm(at.k_proj(a).view(1, T, Hkv, D)).transpose(1, 2)
        v = at.v_proj(a).view(1, T, Hkv, D).transpose(1, 2)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        K = torch.cat([ck, k], 2).repeat_interleave(G, dim=1)
        V = torch.cat([cv, v], 2).repeat_interleave(G, dim=1)
        mask = torch.cat([cm[:, :, None, :].expand(1, Hkv, T, Lc), causal[None, None].expand(1, Hkv, T, T)], -1)
        mask = mask.repeat(1, G, 1, 1) if MASK_MODE == "repeat" else mask.repeat_interleave(G, dim=1)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=D ** -0.5)
        x = x + at.o_proj(o.transpose(1, 2).reshape(1, T, Hq * D))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(m.norm(x))[0].float()


def tf_stats(logits, target):
    """Disagreements of argmax with the reference tokens, first disagreement, mean NLL of the reference."""
    tgt = torch.tensor(target, device=logits.device)
    lp = logits.log_softmax(-1)
    dis = (logits.argmax(-1) != tgt).nonzero().flatten().tolist()
    return dict(n_dis=len(dis), first=dis[0] if dis else -1, nll=float(-lp[torch.arange(len(target)), tgt].mean()))


def tf_report(a, cfgs, recs, out_dir):
    n = len(recs)
    full_dis = sum(r["full"]["n_dis"] for r in recs)
    full_nll = sum(r["full"]["nll"] for r in recs) / n
    md = (f"Teacher-forced A1 reference, {n} samples. Uncompressed cache: {full_dis} disagreements in total "
          f"(numerical noise of the batched forward), mean NLL {full_nll:.4f}.\n\n")
    md += "| cfg | CR (no LZMA) | same | disagreements | mean dNLL | disagreements by task |\n|---|---|---|---|---|---|\n"
    rows = []
    for name, _ in cfgs:
        tfs = [r["cfg"][name]["tf"] for r in recs]
        by = {}
        for r in recs:
            d = r["cfg"][name]["tf"]["n_dis"]
            if d:
                by[r["task"]] = by.get(r["task"], 0) + d
        row = dict(cfg=name, cr=sum(r["orig"] for r in recs) / sum(r["cfg"][name]["size"] for r in recs),
                   same=sum(t["n_dis"] == 0 for t in tfs) / n, dis=sum(t["n_dis"] for t in tfs),
                   dnll=sum(t["nll"] - r["full"]["nll"] for t, r in zip(tfs, recs)) / n, by_task=by)
        rows.append(row)
        md += f"| {name} | {row['cr']:.1f} | {row['same']:.2f} | {row['dis']} | {row['dnll']:.4f} | {by} |\n"
    json.dump({"args": vars(a), "rows": rows, "records": recs}, open(os.path.join(out_dir, "sweep.json"), "w"), indent=1)
    open(os.path.join(out_dir, "table.md"), "w").write(md)
    print(md)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/dev.jsonl")
    p.add_argument("--submission", default="std/compress.py")
    p.add_argument("--modes", default="A1")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--cfg", action="append", required=True)
    p.add_argument("--tf", action="store_true",
                   help="teacher-force the uncompressed A1 answer instead of generating (fast, low-noise proxy)")
    p.add_argument("--tasks", default="", help="comma-separated task filter")
    p.add_argument("--mask-mode", default="ok", choices=["ok", "ignore", "repeat"],
                   help="with --tf: emulate an evaluator that ignores masks or maps them to the wrong heads")
    p.add_argument("--pos-mode", default="orig", choices=["orig", "cachelen"],
                   help="with --tf: positions of new tokens from the original length (spec) or the cache length")
    a = p.parse_args()
    global MASK_MODE
    MASK_MODE = a.mask_mode
    if a.tf:
        a.modes = "A1"
    model, tok = load_model(a.model, a.gpu_mem or None)
    eos = eos_ids(model, tok)
    mod = load_submission(a.submission)
    cfgs = [parse_cfg(c) for c in a.cfg]
    comps = {}
    for name, attrs in cfgs:
        c = mod.KVCompressor(model, tok)
        c.use_lzma = False
        for k, v in attrs.items():
            setattr(c, k, v)
        comps[name] = c
    probe = next(iter(comps.values()))
    dec = Decoder(model)
    base = json.load(open(BASE_CACHE)) if os.path.exists(BASE_CACHE) else {}
    modes = a.modes.split(",")
    data = read_jsonl(a.data)
    if a.tasks:
        data = [ex for ex in data if ex["task"] in a.tasks.split(",")]
    data = data[: a.limit or None]
    out_dir = os.path.join("runs", a.name)
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    for i, ex in enumerate(data):
        ids = build_input_ids(tok, ex["prompt"])
        S = ids.shape[1]
        kv, queries, first, _ = prefill(model, ids, probe)
        orig = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv)
        bt = {}
        for m in modes:
            key = f"{a.model}|{ex['id']}|{m}|{a.max_new}|sdpa"
            if key not in base:
                base[key] = dec.run([(k, v) for k, v in kv], ids, S, m, first, a.max_new, eos)
            bt[m] = base[key]
        rec = dict(i=i, id=ex["id"], task=ex["task"], S=S, orig=orig, cfg={})
        info = {"input_ids": ids.clone(), "context_length": S, "query_window": probe.query_window}
        line = []
        if a.tf:
            ref = bt["A1"]
            feed = [int(ids.view(-1)[-1])] + ref[:-1]
            rec["full"] = tf_stats(tf_logits(model, [(k, v) for k, v in kv], feed, S), ref)
            # "cachelen" emulates an evaluator that numbers new tokens from the restored cache length
            pos_of = (lambda lay: S) if a.pos_mode == "orig" else (lambda lay: lay[0][0].shape[2])
        for name, comp in comps.items():
            t = time.time()
            obj = comp.compress(kv, queries, info)
            torch.cuda.synchronize()
            tc = time.time() - t
            buf = io.BytesIO()
            torch.save(obj, buf)
            size = buf.tell()
            obj = torch.load(io.BytesIO(buf.getvalue()), map_location="cuda", weights_only=False)
            with ModelTrap():
                layers = comp.decompress(obj)
            validate_layers(layers, model.config.num_hidden_layers, model.config.num_key_value_heads,
                            model.config.head_dim, S)
            r = dict(size=size, t_compress=tc, modes={})
            if a.tf:
                r["tf"] = tf_stats(tf_logits(model, layers, feed, pos_of(layers)), ref)
                rec["cfg"][name] = r
                line.append(f"{name}={orig/size:.0f}x dis={r['tf']['n_dis']}")
                del layers, obj
                continue
            for m in modes:
                toks = dec.run(layers, ids, S, m, first, a.max_new, eos)
                pred = tok.decode(toks, skip_special_tokens=True)
                bpred = tok.decode(bt[m], skip_special_tokens=True)
                r["modes"][m] = dict(score=score(pred, ex["answers"], ex["metric"]),
                                     base=score(bpred, ex["answers"], ex["metric"]), same=toks == bt[m], pred=pred[:80])
            rec["cfg"][name] = r
            m0 = r["modes"][modes[0]]
            line.append(f"{name}={orig/size:.0f}x {m0['score']:.2f}/{m0['base']:.2f}")
            del layers, obj
        recs.append(rec)
        print(f"[{i+1}/{len(data)}] {ex['task']:<20} S={S:5d} " + "  ".join(line), flush=True)
        del kv, queries
        torch.cuda.empty_cache()
    json.dump(base, open(BASE_CACHE + ".tmp", "w"))
    os.replace(BASE_CACHE + ".tmp", BASE_CACHE)
    if a.tf:
        tf_report(a, cfgs, recs, out_dir)
        return
    rows = []
    for name, _ in cfgs:
        row = {"cfg": name, "cr": sum(r["orig"] for r in recs) / sum(r["cfg"][name]["size"] for r in recs),
               "t_compress_max": max(r["cfg"][name]["t_compress"] for r in recs)}
        for m in modes:
            sc = sum(r["cfg"][name]["modes"][m]["score"] for r in recs)
            bs = sum(r["cfg"][name]["modes"][m]["base"] for r in recs)
            row[f"perf_{m}"] = 100 * sc / bs if bs else float("nan")
            row[f"same_{m}"] = sum(r["cfg"][name]["modes"][m]["same"] for r in recs) / len(recs)
            drops = {}
            for r in recs:
                d = r["cfg"][name]["modes"][m]["base"] - r["cfg"][name]["modes"][m]["score"]
                if d > 0:
                    drops[r["task"]] = round(drops.get(r["task"], 0) + d, 2)
            row[f"drops_{m}"] = drops
        rows.append(row)
    json.dump({"args": vars(a), "rows": rows, "records": recs}, open(os.path.join(out_dir, "sweep.json"), "w"), indent=1)
    md = "| cfg | CR (no LZMA) | " + " | ".join(f"perf {m} | same {m}" for m in modes) + " | lost points by task |\n"
    md += "|---|---|" + "---|---|" * len(modes) + "---|\n"
    for row in rows:
        md += f"| {row['cfg']} | {row['cr']:.1f} | " + " | ".join(
            f"{row[f'perf_{m}']:.2f} | {row[f'same_{m}']:.2f}" for m in modes) + f" | {row[f'drops_{modes[0]}']} |\n"
    open(os.path.join(out_dir, "table.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()

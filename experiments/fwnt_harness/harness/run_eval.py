"""Two-process local evaluation of a compress.py submission.

  .venv/bin/python -m harness.run_eval --model Qwen/Qwen3-4B --data data/dev.jsonl \
      --submission compress.py --out runs/exp1 [--modes C,A1] [--limit 20] [--gpu-mem 9]

Stage 1 (process 1): prefill -> compress() -> torch.save -> size; also the full-cache baseline
answers (cached in runs/baseline_cache.json). Stage 2 (process 2): fresh model + KVCompressor,
decompress() under a model-call trap -> greedy decode -> score. Prints ratio / performance.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch

from harness.common import (Decoder, ModelTrap, build_input_ids, check_imports, eos_ids, hook_snapshot,
                            kv_bytes, load_model, load_submission, prefill, read_jsonl, score,
                            validate_layers, weight_refs)

BASE_CACHE = os.path.join("runs", "baseline_cache.json")


def _base_key(args, ex, mode):
    return f"{args.model}|{ex['id']}|{mode}|{args.max_new}|{args.attn}"


def _load_base():
    if os.path.exists(BASE_CACHE):
        with open(BASE_CACHE) as f:
            return json.load(f)
    return {}


def _save_base(base):
    os.makedirs(os.path.dirname(BASE_CACHE), exist_ok=True)
    tmp = BASE_CACHE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(base, f)
    os.replace(tmp, BASE_CACHE)


def stage_compress(args):
    model, tok = load_model(args.model, args.gpu_mem)
    eos = eos_ids(model, tok)
    mod = load_submission(args.submission)
    h0 = hook_snapshot(model)
    comp = mod.KVCompressor(model, tok)
    assert hook_snapshot(model) == h0, "hook left on the model after __init__"
    refs = weight_refs(comp, model)
    assert not refs, f"compressor keeps references to model weights: {refs}"
    data = read_jsonl(args.data)[: args.limit or None]
    modes = args.modes.split(",")
    dec = Decoder(model, args.attn)
    base = _load_base()
    blob_dir = os.path.join(args.out, "blobs")
    os.makedirs(blob_dir, exist_ok=True)
    recs = []
    for i, ex in enumerate(data):
        ids = build_input_ids(tok, ex["prompt"])
        S = ids.shape[1]
        kv, queries, first, t_pre = prefill(model, ids, comp)
        for mode in modes:
            key = _base_key(args, ex, mode)
            if key not in base:
                base[key] = dec.run([(k, v) for k, v in kv], ids, S, mode, first, args.max_new, eos)
        info = {"input_ids": ids.clone(), "context_length": S, "query_window": getattr(comp, "query_window", 64)}
        orig = kv_bytes(kv)
        torch.cuda.synchronize()
        t0 = time.time()
        obj = comp.compress(kv, queries, info)
        torch.cuda.synchronize()
        t_c = time.time() - t0
        assert hook_snapshot(model) == h0, f"sample {i}: hook left on the model after compress()"
        path = os.path.join(blob_dir, f"{i}.pt")
        t0 = time.time()
        torch.save(obj, path)
        t_s = time.time() - t0
        size = os.path.getsize(path)
        st = comp.stats[-1] if getattr(comp, "stats", None) else {}
        rec = dict(i=i, id=ex["id"], task=ex["task"], S=S, orig=orig, size=size, first=first,
                   t_prefill=t_pre, t_compress=t_c, t_save=t_s, too_big=size > 2 * orig, stats=st)
        recs.append(rec)
        print(f"[c {i+1}/{len(data)}] {ex['task']:<22} S={S:5d} ratio={orig/size:8.1f} "
              f"t_pre={t_pre:5.1f}s t_comp={t_c:5.1f}s k={st.get('k_avg', 0):7.1f} bits={st.get('bits','')} "
              f"nv={st.get('n_verify','')} fb={st.get('fallback','')}", flush=True)
        del kv, queries, obj
        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            _save_base(base)
    _save_base(base)
    with open(os.path.join(args.out, "compress.json"), "w") as f:
        json.dump(recs, f, indent=1)


def stage_restore(args):
    model, tok = load_model(args.model, args.gpu_mem)
    eos = eos_ids(model, tok)
    cfg = model.config
    mod = load_submission(args.submission)
    comp = mod.KVCompressor(model, tok)
    with open(os.path.join(args.out, "compress.json")) as f:
        recs = json.load(f)
    data = read_jsonl(args.data)
    base = _load_base()
    modes = args.modes.split(",")
    dec = Decoder(model, args.attn)
    h0 = hook_snapshot(model)
    for rec in recs:
        ex = data[rec["i"]]
        ids = build_input_ids(tok, ex["prompt"])
        S = rec["S"]
        obj = torch.load(os.path.join(args.out, "blobs", f"{rec['i']}.pt"), weights_only=False)
        torch.cuda.synchronize()
        t0 = time.time()
        with ModelTrap():
            layers = comp.decompress(obj)
        torch.cuda.synchronize()
        rec["t_decompress"] = time.time() - t0
        assert hook_snapshot(model) == h0, "hook left on the model after decompress()"
        validate_layers(layers, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, S)
        rec["kept"] = sum(int(x[2].sum()) if len(x) == 3 else x[0].shape[1] * x[0].shape[2] for x in layers)
        rec["modes"] = {}
        for mode in modes:
            t0 = time.time()
            toks = dec.run(layers, ids, S, mode, rec["first"], args.max_new, eos)
            t_dec = time.time() - t0
            btoks = base[_base_key(args, ex, mode)]
            pred = tok.decode(toks, skip_special_tokens=True)
            bpred = tok.decode(btoks, skip_special_tokens=True)
            rec["modes"][mode] = dict(pred=pred, base=bpred, same=toks == btoks, t_decode=t_dec,
                                      score=score(pred, ex["answers"], ex["metric"]),
                                      base_score=score(bpred, ex["answers"], ex["metric"]))
        m0 = rec["modes"][modes[0]]
        print(f"[r {rec['i']+1}/{len(recs)}] {ex['task']:<22} same={m0['same']!s:5} "
              f"score={m0['score']:.2f}/{m0['base_score']:.2f} pred={m0['pred'][:50]!r}", flush=True)
        del layers
        torch.cuda.empty_cache()
    summary = summarize(recs, modes)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": vars(args), "summary": summary, "records": recs}, f, indent=1)
    print(json.dumps(summary, indent=1))


def summarize(recs, modes):
    out = {"n": len(recs), "ratio": sum(r["orig"] for r in recs) / sum(r["size"] for r in recs),
           "too_big": sum(r["too_big"] for r in recs)}
    for mode in modes:
        sc = sum(r["modes"][mode]["score"] for r in recs)
        bs = sum(r["modes"][mode]["base_score"] for r in recs)
        out[f"perf_{mode}"] = 100 * sc / bs if bs else None
        out[f"same_{mode}"] = sum(r["modes"][mode]["same"] for r in recs) / len(recs)
        out[f"base_acc_{mode}"] = bs / len(recs)
    tot = [r["t_prefill"] + r["t_compress"] + r["t_save"] + r.get("t_decompress", 0) +
           r["modes"][modes[0]]["t_decode"] for r in recs]
    out["time_total_max"] = max(tot)
    out["time_total_mean"] = statistics.mean(tot)
    out["t_compress_max"] = max(r["t_compress"] for r in recs)
    tasks = sorted({r["task"] for r in recs})
    out["per_task"] = {}
    for t in tasks:
        rs = [r for r in recs if r["task"] == t]
        m = modes[0]
        out["per_task"][t] = dict(
            n=len(rs), ratio=round(sum(r["orig"] for r in rs) / sum(r["size"] for r in rs), 1),
            same=round(sum(r["modes"][m]["same"] for r in rs) / len(rs), 2),
            score=round(sum(r["modes"][m]["score"] for r in rs), 2),
            base=round(sum(r["modes"][m]["base_score"] for r in rs), 2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/dev.jsonl")
    p.add_argument("--submission", default="compress.py")
    p.add_argument("--out", required=True)
    p.add_argument("--modes", default="C,A1")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0, help="GiB on GPU; >0 enables CPU offload")
    p.add_argument("--stage", default="all", choices=["all", "compress", "restore"])
    args = p.parse_args()
    if args.stage == "compress":
        return stage_compress(args)
    if args.stage == "restore":
        return stage_restore(args)
    bad = check_imports(args.submission)
    assert not bad, f"disallowed imports: {bad}"
    size = os.path.getsize(args.submission)
    assert size <= 1 << 20, "compress.py over 1 MiB"
    os.makedirs(args.out, exist_ok=True)
    argv = sys.argv[1:]
    if "--stage" in argv:
        j = argv.index("--stage")
        argv = argv[:j] + argv[j + 2:]
    base_cmd = [sys.executable, "-m", "harness.run_eval"] + argv
    for stage in ("compress", "restore"):
        r = subprocess.run(base_cmd + ["--stage", stage])
        if r.returncode:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()

"""Fast ablations: one prefill and one oracle per sample, many compressor settings.

  .venv/bin/python -m harness.explore --name bits --limit 48 \
      --cfg "k4v4:bit_cfgs=[(4,4)]" --cfg "k3v3:bit_cfgs=[(3,3)]"

Each --cfg is name:attr=python_literal;attr2=... applied to the KVCompressor instance before
compress(). Reports, per setting, the ratio implied by the verified blob sizes (+ torch.save
overhead) and how many samples fell back; it does not decode with the result (use run_eval
for that on the settings that look best).
"""

import argparse
import ast
import json
import os
import time

import torch

from harness.common import build_input_ids, kv_bytes, load_model, load_submission, prefill, read_jsonl

SAVE_OVERHEAD = 1547  # torch.save of a 1-D uint8 tensor, measured


def parse_cfg(s):
    name, rest = s.split(":", 1)
    attrs = {}
    for kv in filter(None, rest.split(";")):
        k, v = kv.split("=", 1)
        attrs[k.strip()] = ast.literal_eval(v.strip())
    return name, attrs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/dev.jsonl")
    p.add_argument("--submission", default="compress.py")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--cfg", action="append", required=True)
    args = p.parse_args()
    cfgs = [parse_cfg(c) for c in args.cfg]
    model, tok = load_model(args.model, args.gpu_mem)
    mod = load_submission(args.submission)
    comp = mod.KVCompressor(model, tok)
    base_attrs = {k: getattr(comp, k) for _, a in cfgs for k in a}
    data = read_jsonl(args.data)[: args.limit or None]
    out_dir = os.path.join("runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    orig_variants = comp._variants
    for i, ex in enumerate(data):
        ids = build_input_ids(tok, ex["prompt"])
        kv, queries, first, _ = prefill(model, ids, comp)
        info = {"input_ids": ids.clone(), "context_length": ids.shape[1]}
        cache = {}

        def cached_variants(kv_, ids_):
            if "v" not in cache:
                cache["v"] = orig_variants(kv_, ids_)
            v, full = cache["v"]
            return [dict(x) for x in v], full
        comp._variants = cached_variants
        rec = {"i": i, "id": ex["id"], "task": ex["task"], "S": ids.shape[1], "orig": kv_bytes(kv), "cfg": {}}
        for name, attrs in cfgs:
            for k, v in base_attrs.items():
                setattr(comp, k, v)
            for k, v in attrs.items():
                setattr(comp, k, v)
            torch.cuda.synchronize()
            t0 = time.time()
            obj = comp.compress(kv, queries, info)
            torch.cuda.synchronize()
            st = dict(comp.stats[-1])
            st["t_wall"] = time.time() - t0
            st["size"] = obj.numel() + SAVE_OVERHEAD
            rec["cfg"][name] = {k: st.get(k) for k in ("size", "k_avg", "bits", "fallback", "n_verify", "t_wall",
                                                       "t_oracle", "spans")}
        rows.append(rec)
        line = " ".join(f"{n}:{rec['orig']/c['size']:7.0f}{'*' if c['fallback'] else ''}({c['t_wall']:4.1f}s)"
                        for n, c in rec["cfg"].items())
        print(f"[{i+1}/{len(data)}] {ex['task']:<20} S={rec['S']:5d} {line}", flush=True)
        del kv, queries
        torch.cuda.empty_cache()
        with open(os.path.join(out_dir, "explore.json"), "w") as f:
            json.dump(rows, f, indent=1)
    comp._variants = orig_variants
    summarize(rows, [n for n, _ in cfgs], out_dir)


def summarize(rows, names, out_dir):
    orig = sum(r["orig"] for r in rows)
    lines = ["| cfg | ratio | fallbacks | t_mean | t_max | k_median | worst 3 tasks (bytes share) |",
             "|---|---|---|---|---|---|---|"]
    for n in names:
        size = sum(r["cfg"][n]["size"] for r in rows)
        fb = sum(1 for r in rows if r["cfg"][n]["fallback"])
        ts = [r["cfg"][n]["t_wall"] for r in rows]
        ks = sorted(r["cfg"][n]["k_avg"] or 0 for r in rows)
        worst = sorted(rows, key=lambda r: -r["cfg"][n]["size"])[:3]
        w = ", ".join(f"{r['task']}#{r['i']} {100*r['cfg'][n]['size']/size:.0f}%" for r in worst)
        lines.append(f"| {n} | {orig/size:.1f} | {fb} | {sum(ts)/len(ts):.1f} | {max(ts):.1f} | "
                     f"{ks[len(ks)//2]:.1f} | {w} |")
    table = "\n".join(lines)
    with open(os.path.join(out_dir, "table.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()

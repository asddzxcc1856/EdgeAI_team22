"""Run several compress.py configurations (environment overrides) and tabulate the results.

  .venv/bin/python -m harness.sweep --name abl1 --data data/dev.jsonl --limit 40 \
      --cfg "v1:" --cfg "q_only:KVC_SCORE=question" --cfg "k4v2:KVC_BITS=4:2"
"""

import argparse
import json
import os
import subprocess
import sys


def run(cfg_name, env_str, args):
    out = os.path.join("runs", args.name, cfg_name)
    env = dict(os.environ)
    for kv in filter(None, env_str.split(";")):
        k, v = kv.split("=", 1)
        env[k] = v
    if not os.path.exists(os.path.join(out, "results.json")) or args.force:
        cmd = [sys.executable, "-m", "harness.run_eval", "--model", args.model, "--data", args.data,
               "--out", out, "--modes", args.modes, "--limit", str(args.limit)]
        if args.gpu_mem:
            cmd += ["--gpu-mem", str(args.gpu_mem)]
        with open(out + ".log", "w") if os.makedirs(out, exist_ok=True) is None else None as log:
            r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            return {"cfg": cfg_name, "error": f"exit {r.returncode}, see {out}.log"}
    with open(os.path.join(out, "results.json")) as f:
        res = json.load(f)
    s = res["summary"]
    recs = res["records"]
    st = [r["stats"] for r in recs]
    row = {"cfg": cfg_name, "env": env_str, "ratio": round(s["ratio"], 2)}
    for m in args.modes.split(","):
        row[f"perf_{m}"] = round(s[f"perf_{m}"], 2) if s.get(f"perf_{m}") is not None else None
        row[f"same_{m}"] = round(s[f"same_{m}"], 3)
    row["t_comp_mean"] = round(sum(r["t_compress"] for r in recs) / len(recs), 2)
    row["t_comp_max"] = round(max(r["t_compress"] for r in recs), 2)
    row["fallbacks"] = sum(1 for x in st if x.get("fallback"))
    ks = sorted(x.get("k_avg", 0) for x in st)
    row["k_median"] = round(ks[len(ks) // 2], 1) if ks else None
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/dev.jsonl")
    p.add_argument("--modes", default="C,A1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--cfg", action="append", required=True, help="name:ENV=VAL;ENV2=VAL2")
    args = p.parse_args()
    rows = []
    for c in args.cfg:
        name, env_str = c.split(":", 1)
        row = run(name, env_str, args)
        rows.append(row)
        print(json.dumps(row), flush=True)
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    table = "\n".join(lines)
    os.makedirs(os.path.join("runs", args.name), exist_ok=True)
    with open(os.path.join("runs", args.name, "table.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()

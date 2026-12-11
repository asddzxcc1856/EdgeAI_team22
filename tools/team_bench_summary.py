"""Summarise teammates' real_runner results for the cmp* runs: per method and source, on the samples where every
compared method succeeded. CR = sum(original)/sum(serialized); Perf = 100 * sum(score)/sum(baseline_score).

usage: python tools/team_bench_summary.py [results_dir]
"""
import collections
import glob
import json
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "/mnt/bapve/thome/mctsai/edge_ai/hackathon/team_main/experiments/results"
rows = collections.defaultdict(dict)        # (source, sample) -> method -> rec (latest run wins)
for d in sorted(glob.glob(f"{R}/*-cmp*")):
    name = os.path.basename(d).split("-", 2)[2]          # cmpL4096b_ours_sub8
    tag, meth = name.split("_", 1)
    src = tag[3:].rstrip("abcd") or tag
    for line in open(f"{d}/raw_results.jsonl"):
        r = json.loads(line)
        if r.get("status") == "success" and r.get("score") is not None:
            rows[(src, r["sample_id"])][meth] = r
methods = sorted({m for v in rows.values() for m in v})
by_src = collections.defaultdict(list)
for (src, sid), v in rows.items():
    if all(m in v for m in methods):
        by_src[src].append(v)
print(f"{'set':8s} {'n':>4s} " + "".join(f"{m:>26s}" for m in methods))
tot = {m: [0, 0, 0.0, 0.0] for m in methods}
for src in sorted(by_src, key=lambda s: (len(s), s)):
    vs = by_src[src]
    cells = []
    for m in methods:
        o = sum(v[m]["original_bytes"] for v in vs)
        c = sum(v[m]["serialized_bytes"] for v in vs)
        s = sum(v[m]["score"] for v in vs)
        b = sum(v[m]["baseline_score"] for v in vs)
        t = tot[m]
        t[0] += o; t[1] += c; t[2] += s; t[3] += b
        cells.append(f"{o / c:8.2f}x  perf {100 * s / max(b, 1e-9):6.1f}")
    print(f"{src:8s} {len(vs):4d} " + "".join(f"{x:>26s}" for x in cells))
n = sum(len(v) for v in by_src.values())
print(f"{'ALL':8s} {n:4d} " + "".join(f"{f'{t[0] / max(t[1], 1):8.2f}x  perf {100 * t[2] / max(t[3], 1e-9):6.1f}':>26s}"
                                      for t in tot.values()))

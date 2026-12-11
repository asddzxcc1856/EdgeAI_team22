"""Summarize methods/sel/screen.py output: python methods/sel/analyze_screen.py results/sel_screen_s*.jsonl
Per task: mean excess NLL over the full cache (lower = better) and mean argmax-agreement prefix fraction."""
import collections
import json
import sys

rows = []
for f in sys.argv[1:]:
    rows += [json.loads(l) for l in open(f)]
names = [k for k in rows[0] if isinstance(rows[0][k], dict) and "nll" in rows[0][k] and k != "full"]
tasks = sorted({r["task"] for r in rows})
print(f"n={len(rows)}  metric: mean excess NLL/token vs full (x100) | prefix-agreement (%)")
print(f"{'variant':14s}" + "".join(f"{t.replace('ruler_', '').replace('lb_', '')[:10]:>11s}" for t in tasks) + f"{'ALL':>9s}{'pref':>7s}")
for n in names:
    line = f"{n:14s}"
    for t in tasks:
        rs = [r for r in rows if r["task"] == t]
        line += f"{100 * sum(r[n]['nll'] - r['full']['nll'] for r in rs) / len(rs):11.1f}"
    ex = sum(r[n]["nll"] - r["full"]["nll"] for r in rows) / len(rows)
    pf = sum(r[n]["prefix"] for r in rows) / len(rows)
    line += f"{100 * ex:9.1f}{100 * pf:7.1f}"
    print(line)
print()
print("robust: % of samples with excess NLL/token > 0.05 (lower = better) | per task")
print(f"{'variant':14s}" + "".join(f"{t.replace('ruler_', '').replace('lb_', '')[:10]:>11s}" for t in tasks) + f"{'ALL':>9s}")
for n in names:
    line = f"{n:14s}"
    for t in tasks:
        rs = [r for r in rows if r["task"] == t]
        line += f"{100 * sum((r[n]['nll'] - r['full']['nll']) > 0.05 for r in rs) / len(rs):11.0f}"
    line += f"{100 * sum((r[n]['nll'] - r['full']['nll']) > 0.05 for r in rows) / len(rows):9.1f}"
    print(line)
pf = sum(r["full"]["prefix"] for r in rows) / len(rows)
print(f"{'full':14s}" + " " * 11 * len(tasks) + f"{0:9.1f}{100 * pf:7.1f}")
t = collections.defaultdict(float)
for r in rows:
    for k, v in r["t"].items():
        t[k] += v
print("mean scorer time (s):", {k: round(v / len(rows), 2) for k, v in t.items()})

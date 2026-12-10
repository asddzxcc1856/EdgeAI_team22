"""Compare a method run against the uncompressed baseline run (leaderboard-style metrics).

performance = 100 * sum(method scores) / sum(baseline scores)   (over samples present in both)
ratio       = sum(orig bytes) / sum(compressed bytes)
Usage: python harness/report.py results/baseline_dev.jsonl results/foo_dev.jsonl [more runs...]
"""
import json
import sys
from collections import defaultdict


def load(p):
    return {r["id"]: r for r in (json.loads(l) for l in open(p))}


def main():
    base = load(sys.argv[1])
    for p in sys.argv[2:]:
        run = load(p)
        ids = [i for i in run if i in base]
        if not ids:
            print(p, "no overlap")
            continue
        sb = sum(base[i]["score"] for i in ids)
        sm = sum(run[i]["score"] for i in ids)
        ratio = sum(run[i]["orig_bytes"] for i in ids) / sum(run[i]["comp_bytes"] for i in ids)
        agree = sum(run[i]["pred"].strip() == base[i]["pred"].strip() for i in ids) / len(ids)
        tmax = max(run[i]["t_total"] for i in ids)
        print(f"== {p}\n   n={len(ids)} ratio={ratio:.2f} perf={100 * sm / max(sb, 1e-9):.2f} "
              f"(abs {sm:.1f}/{sb:.1f}) exact_agree={agree:.2f} t_max={tmax:.1f}s")
        bt = defaultdict(lambda: [0.0, 0.0, 0])
        for i in ids:
            t = run[i]["task"]
            bt[t][0] += run[i]["score"]
            bt[t][1] += base[i]["score"]
            bt[t][2] += 1
        line = []
        for t, (a, b, n) in sorted(bt.items()):
            line.append(f"{t.replace('ruler_', '').replace('lb_', 'lb:')}={a:.1f}/{b:.1f}")
        print("   " + "  ".join(line))
        losses = [(base[i]["score"] - run[i]["score"], i) for i in ids if base[i]["score"] - run[i]["score"] > 0.01]
        for d, i in sorted(losses, reverse=True)[:8]:
            print(f"   LOSS {d:.2f} {i}: base={base[i]['pred'][:50]!r} got={run[i]['pred'][:50]!r}")


if __name__ == "__main__":
    main()

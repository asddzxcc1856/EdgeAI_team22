"""per-task score sums: python harness/bytask.py base.jsonl a.jsonl b.jsonl ..."""
import json, sys, collections
fs = sys.argv[1:]
R = [{json.loads(l)["id"]: json.loads(l) for l in open(f)} for f in fs]
ids = set.intersection(*[set(r) for r in R])
d = collections.defaultdict(lambda: [0.0] * (len(fs) + 1))
for i in ids:
    t = R[0][i].get("task", i.rsplit("_", 1)[0])
    for j, r in enumerate(R):
        d[t][j] += r[i]["score"]
    d[t][-1] += 1
print(f"{'task':28s}" + "".join(f"{f.split('/')[-1][:18]:>20s}" for f in fs) + "     n")
for t, v in sorted(d.items()):
    print(f"{t:28s}" + "".join(f"{x:20.2f}" for x in v[:-1]) + f"{int(v[-1]):6d}")
tot = [sum(v[j] for v in d.values()) for j in range(len(fs))]
print(f"{'TOTAL':28s}" + "".join(f"{x:20.2f}" for x in tot))

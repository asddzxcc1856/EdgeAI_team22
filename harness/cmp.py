"""Compare runs on their common sample ids: python harness/cmp.py baseline.jsonl run1.jsonl run2.jsonl ..."""
import json
import sys

load = lambda f: {json.loads(l)["id"]: json.loads(l) for l in open(f)}
base = load(sys.argv[1])
runs = {f: load(f) for f in sys.argv[2:]}
common = set(base)
for r in runs.values():
    common &= set(r)
print(f"common samples: {len(common)}")
for f, r in runs.items():
    o = sum(r[i]["orig_bytes"] for i in common)
    c = sum(r[i]["comp_bytes"] for i in common)
    bs = sum(base[i]["score"] for i in common)
    ms = sum(r[i]["score"] for i in common)
    print(f"{f.split('/')[-1]:40s} ratio={o / c:7.2f} perf={100 * ms / bs:6.2f}")

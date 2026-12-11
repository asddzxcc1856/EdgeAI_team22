"""Create a method variant with config overrides and (optionally) queue it.

python harness/variant.py snapquant k05b4 KEEP_FRAC=0.05 K_BITS=4 V_BITS=4 [--data dev] [--prio 10] [--tasks ...] [--no-queue]
-> methods/snapquant__k05b4/compress.py, queue/<prio>_snapquant__k05b4_dev.job
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base, tag, *rest = sys.argv[1:]
opts = {"data": "dev", "prio": "10", "tasks": "", "queue": True, "limit": ""}
over = {}
i = 0
while i < len(rest):
    a = rest[i]
    if a == "--no-queue":
        opts["queue"] = False
    elif a.startswith("--"):
        opts[a[2:]] = rest[i + 1]
        i += 1
    else:
        k, v = a.split("=", 1)
        over[k] = v
    i += 1
src = open(f"{ROOT}/methods/{base}/compress.py").read()
for k, v in over.items():
    pat = re.compile(rf"^{k}\s*=.*$", re.M)
    if not pat.search(src):
        sys.exit(f"config {k} not found in {base}")
    src = pat.sub(f"{k} = {v}", src, count=1)
name = f"{base}__{tag}"
os.makedirs(f"{ROOT}/methods/{name}", exist_ok=True)
open(f"{ROOT}/methods/{name}/compress.py", "w").write(src)
if opts["queue"]:
    job = f"--method methods/{name}/compress.py --data data/{opts['data']}.jsonl --out results/{name}_{opts['data']}.jsonl"
    if opts["tasks"]:
        job += f" --tasks {opts['tasks']}"
    if opts["limit"]:
        job += f" --limit {opts['limit']}"
    open(f"{ROOT}/queue/{opts['prio']}_{name}_{opts['data']}.job", "w").write(job)
print(name)

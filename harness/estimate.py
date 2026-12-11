"""Grader estimate = mean(hard-set perf, mean(dev perf, test perf)), each relative to the uncompressed baseline.
Calibrated on two graded submissions: sub8 (tc k16b192) 78.1 / 96.4 -> 87.2 (grader 87.0);
teammate v2 94.8 / ~102.5 -> ~98.7 (grader 99.9).
usage: python harness/estimate.py NAME:HARD.jsonl[,DEV.jsonl[,TEST.jsonl]] ...
Missing dev/test -> estimate marked '*' using only what exists (hard alone reads ~5-9 low).
"""
import json
import sys

BASE = {"hard": "results/hard_baseline.jsonl", "dev": "results/qa_baseline_dev.jsonl",
        "test": "results/qa_baseline_test.jsonl"}


def load(f):
    out = {}
    for line in open(f):
        r = json.loads(line)
        out[r["id"]] = r
    return out


def perf(f, base):
    try:
        R = load(f)
    except FileNotFoundError:
        return None
    B = load(base)
    ids = [i for i in R if i in B]
    if not ids:
        return None
    bs = sum(B[i]["score"] for i in ids)
    ms = sum(R[i]["score"] for i in ids)
    o = sum(R[i].get("orig_bytes", 0) for i in ids)
    c = sum(R[i].get("comp_bytes", 0) for i in ids)
    return 100 * ms / bs, len(ids), (o / c if c else float("nan"))


print(f"{'name':22s} {'ratio':>6s} {'hard':>12s} {'dev':>12s} {'test':>12s} {'estimate':>9s}")
for arg in sys.argv[1:]:
    name, files = arg.split(":", 1)
    parts = files.split(",")
    res = {}
    for k, f in zip(("hard", "dev", "test"), parts):
        if f:
            res[k] = perf(f, BASE[k])
    cell = lambda k: f"{res[k][0]:6.1f} n={res[k][1]:3d}" if res.get(k) else f"{'-':>12s}"
    dt = [res[k][0] for k in ("dev", "test") if res.get(k)]
    est, mark = None, ""
    if res.get("hard") and dt:
        est = (res["hard"][0] + sum(dt) / len(dt)) / 2
        mark = "" if len(dt) == 2 and res["hard"][1] >= 100 else "*"
    elif res.get("hard"):
        est, mark = res["hard"][0] + 7, "*"
    ratio = res["hard"][2] if res.get("hard") else float("nan")
    print(f"{name:22s} {ratio:6.1f} {cell('hard')} {cell('dev')} {cell('test')} "
          f"{(f'{est:7.1f}{mark}' if est is not None else '-'):>9s}")

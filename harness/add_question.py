"""Add the raw question text to data/*.jsonl so the harness can split prompt = context part | question part
(kvpress-style protocol: only the context is prefilled/compressed, the question is fed after decompress)."""
import glob
import json

import pandas as pd

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
cache = {}


def src(rid):
    if rid.startswith("ruler"):
        L, rest = rid[5:].split("_", 1)
        idx = int(rest.rsplit("_", 1)[1])
        key = ("ruler", L)
        path = f"{ROOT}/data/ruler/{L}/test-00000-of-00001.parquet"
    else:
        t, idx = rid[3:].rsplit("_", 1)
        idx = int(idx)
        key = ("lb", t)
        path = f"{ROOT}/data/longbench/{t}/test-00000-of-00001.parquet"
    if key not in cache:
        cache[key] = pd.read_parquet(path)
    return cache[key].iloc[idx]


for f in sorted(glob.glob(f"{ROOT}/data/*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    bad = 0
    for r in rows:
        q = src(r["id"])["question"].strip()
        cut = r["prompt_text"].rfind("\n\n" + q)
        if cut < 0:
            bad += 1
        r["question"] = q
        r["q_cut"] = cut
    with open(f, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f, len(rows), "unsplittable:", bad)

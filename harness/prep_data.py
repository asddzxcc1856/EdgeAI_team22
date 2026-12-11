"""Build local proxy eval sets (the real leaderboard questions are hidden).

RULER (simonjegou/ruler, kvpress format) at 4k/8k/16k + a few LongBench QA tasks.
Prompts use Qwen3 chat template with enable_thinking=False; only 4k-16k token prompts kept.
Output: data/<name>.jsonl with fields id, task, length_bucket, prompt_text, n_tokens, refs, metric, max_new_tokens
"""
import ast
import json
import random
import sys

import pandas as pd
from transformers import AutoTokenizer

ROOT = "/mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22"
tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/Qwen3-8B")


ANSWER_PREFIX = "--answer-prefix" in sys.argv


def build_prompt(context, question, answer_prefix=""):
    user = context.strip() + "\n\n" + question.strip()
    msgs = [{"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if ANSWER_PREFIX and answer_prefix:
        p += answer_prefix.strip()
    return p


def ruler_rows(L):
    df = pd.read_parquet(f"{ROOT}/data/ruler/{L}/test-00000-of-00001.parquet")
    for i, r in df.iterrows():
        refs = ast.literal_eval(r["answer"]) if isinstance(r["answer"], str) else list(r["answer"])
        metric = "part" if r["task"].startswith("qa") else "all"
        yield dict(id=f"ruler{L}_{r['task']}_{i}", task=f"ruler_{r['task']}", length_bucket=str(L),
                   context=r["context"], question=r["question"], answer_prefix=r["answer_prefix"],
                   refs=[str(x) for x in refs], metric=metric,
                   max_new_tokens=int(r["max_new_tokens"]))


def lb_rows(t):
    df = pd.read_parquet(f"{ROOT}/data/longbench/{t}/test-00000-of-00001.parquet")
    for i, r in df.iterrows():
        yield dict(id=f"lb_{t}_{i}", task=f"lb_{t}", length_bucket="lb", context=r["context"], question=r["question"],
                   answer_prefix=r["answer_prefix"],
                   refs=[str(x) for x in r["answers"]], metric="part", max_new_tokens=int(r["max_new_tokens"]))


def finalize(row):
    p = build_prompt(row.pop("context"), row.pop("question"), row.pop("answer_prefix"))
    n = len(tok(p)["input_ids"])
    row["prompt_text"], row["n_tokens"] = p, n
    return row


def sample(rows, k, rng, used):
    rows = [r for r in rows if r["id"] not in used]
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) >= k:
            break
        r = finalize(dict(r))
        if 4000 <= r["n_tokens"] <= 16384:
            out.append(r)
            used.add(r["id"])
    return out


def main():
    per_task = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    suffix = "_ap" if ANSWER_PREFIX else ""
    rng = random.Random(1 if ANSWER_PREFIX else 0)
    used = set()
    sets = {"dev": [], "test": []}
    ruler_by = {}
    for L in ["4096", "8192", "16384"]:
        for r in ruler_rows(L):
            ruler_by.setdefault((L, r["task"]), []).append(r)
    lb_by = {}
    for t in ["hotpotqa_e", "2wikimqa_e", "multifieldqa_en_e", "triviaqa_e", "passage_retrieval_en_e", "qasper_e"]:
        lb_by[t] = list(lb_rows(t))
    for name in ["dev", "test"]:
        for key, rows in sorted(ruler_by.items()):
            sets[name] += sample(rows, per_task, rng, used)
        for t, rows in lb_by.items():
            sets[name] += sample(rows, 4, rng, used)
        with open(f"{ROOT}/data/{name}{suffix}.jsonl", "w") as f:
            for r in sets[name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ns = [r["n_tokens"] for r in sets[name]]
        print(name, len(ns), "tokens min/mean/max", min(ns), sum(ns) // len(ns), max(ns))


if __name__ == "__main__":
    main()

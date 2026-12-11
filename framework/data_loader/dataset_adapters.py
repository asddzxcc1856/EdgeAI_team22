"""Adapters: external benchmark datasets -> framework item schema
   {id, category, prompt, answers(list[str]), match("all"|"part"), max_new_tokens, meta}.

Scoring here is the *local* stand-in for the official rule (case-insensitive string matching):
 - match="all"  : fraction of reference answers contained in the prediction (RULER string_match_all)
 - match="part" : 1 if ANY reference is contained (RULER string_match_part, used for QA tasks)
Datasets live in datasets/external/ (downloaded from Hugging Face; gitignored).
"""
from __future__ import annotations

import ast
import json
import random
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT

EXT = ROOT / "datasets" / "external"
RULER_PART_TASKS = {"qa_1", "qa_2"}          # RULER scores QA with string_match_part
import os
MIN_TOK, MAX_TOK = 3500, int(os.environ.get("MAX_TOK", 16384))   # competition context range (Qwen tokens)


def _parse_answers(a):
    if isinstance(a, (list, tuple)):
        return [str(x) for x in a]
    try:
        v = ast.literal_eval(a)
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
    except Exception:
        return [str(a)]


def ruler_items(lengths=(4096, 8192, 16384), per_task=1, seed=0, tasks=None, tok=None) -> list:
    """Pre-generated RULER (KVPress build `simonjegou/ruler`): 13 tasks x 500 samples x {4096,8192,16384}."""
    import pyarrow.parquet as pq
    out = []
    for L in lengths:
        rows = pq.read_table(EXT / "ruler" / str(L) / "test-00000-of-00001.parquet").to_pylist()
        by = {}
        for i, r in enumerate(rows):
            by.setdefault(r["task"], []).append((i, r))
        for task in sorted(by):
            if tasks and task not in tasks:
                continue
            rng = random.Random(f"{seed}-{L}-{task}")
            cand = rng.sample(by[task], len(by[task]))
            picked = 0
            for i, r in cand:
                prompt = r["context"] + "\n\n" + r["question"]
                if tok is not None:
                    n = len(tok(prompt, add_special_tokens=False).input_ids)
                    if not (MIN_TOK <= n <= MAX_TOK - 64):
                        continue
                out.append({"id": f"ruler-{L}-{task}-{i}", "category": f"ruler/{task}", "prompt": prompt,
                            "answers": _parse_answers(r["answer"]),
                            "match": "part" if task in RULER_PART_TASKS else "all",
                            "max_new_tokens": int(r["max_new_tokens"]),
                            "meta": {"source": "ruler", "length_cfg": L, "task": task, "row": i, "seed": seed}})
                picked += 1
                if picked >= per_task:
                    break
    return out


# LongBench short-answer tasks only (string matching is meaningful there). Prompts follow LongBench's
# dataset2prompt templates (reproduced approximately from the public repo; verify before publishing numbers).
_LB_PROMPT = {
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
}


def longbench_items(per_task=2, seed=0, tasks=None, tok=None) -> list:
    out = []
    for task, tmpl in _LB_PROMPT.items():
        if tasks and task not in tasks:
            continue
        rows = [json.loads(l) for l in open(EXT / "LongBench" / "data" / f"{task}.jsonl")]
        rng = random.Random(f"{seed}-lb-{task}")
        idx = list(range(len(rows))); rng.shuffle(idx)
        picked = 0
        for i in idx:
            r = rows[i]
            prompt = tmpl.format(context=r["context"], input=r["input"])
            if tok is not None:
                n = len(tok(prompt, add_special_tokens=False).input_ids)
                if not (MIN_TOK <= n <= MAX_TOK - 64):
                    continue
            out.append({"id": f"longbench-{task}-{i}", "category": f"longbench/{task}", "prompt": prompt,
                        "answers": [str(a) for a in r["answers"]], "match": "part", "max_new_tokens": 32,
                        "meta": {"source": "longbench", "task": task, "row": i, "seed": seed}})
            picked += 1
            if picked >= per_task:
                break
    return out


SOURCES = {"ruler": ruler_items, "longbench": longbench_items}

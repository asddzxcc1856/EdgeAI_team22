"""Build qa-split evaluation items (context and question kept apart), for the protocol the official grader
appears to use: only the context is prefilled and compressed; the question is fed after decompress().

Run with the team venv (has pyarrow):
  ~/projects/edgeai/EdgeAI_team22/.venv/bin/python harness/make_qa_data.py --out data/qa_cal.jsonl --seed 1 \
      --ruler 4096:1,8192:1 --longbench 2
Sources: KVPress RULER build (simonjegou/ruler parquet) and LongBench jsonl from the team repo's datasets/external.
"""
import argparse
import ast
import json
import random
from pathlib import Path

EXT = Path.home() / "projects/edgeai/EdgeAI_team22/datasets/external"
RULER_PART = {"qa_1", "qa_2"}

# LongBench prompts (as in the team's adapters), split at the end of the context.
LB = {
    "hotpotqa": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}",
                 "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
    "2wikimqa": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}",
                 "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
    "musique": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}",
                "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
    "multifieldqa_en": ("Read the following text and answer briefly.\n\n{context}",
                        "\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}",
                 "\n\n{input}"),
    "passage_retrieval_en": ("Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}",
                             "\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: "),
}


def answers_of(a):
    if isinstance(a, (list, tuple)):
        return [str(x) for x in a]
    try:
        v = ast.literal_eval(a)
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
    except Exception:
        return [str(a)]


# Markers that start the question part of the prompts built by harness/make_data.py (last occurrence).
SPLIT_MARK = {
    "hotpotqa": "\n\nAnswer the question based on the given passages.",
    "2wikimqa": "\n\nAnswer the question based on the given passages.",
    "musique": "\n\nAnswer the question based on the given passages.",
    "multifieldqa_en": "\n\nNow, answer the following question",
    "passage_retrieval_en": "\n\nThe following is an abstract.",
    "passage_count": "\n\nPlease enter the final count",
    "qasper": "\n\n Answer the question based on the above article",
}
SYNTH = {"niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "niah_uuid", "vt", "cwe"}


def split_existing(path):
    """Items of data/dev.jsonl / heldout.jsonl (question embedded at the end) -> context / question."""
    out = []
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        pr, t = r["prompt"], r["task"]
        if t in SYNTH:
            cut = pr.rfind("\n")
        elif t in SPLIT_MARK:
            cut = pr.rfind(SPLIT_MARK[t])
        else:
            continue  # triviaqa: no reliable marker
        if cut <= 0:
            continue
        out.append(dict(id=r["id"], task=t, source=r["source"], length_cfg=r["n_tokens"], context=pr[:cut],
                        question=pr[cut:], answers=r["answers"], metric=r["metric"],
                        max_new_tokens=128 if t in ("cwe", "vt", "niah_multivalue", "niah_multiquery") else 64))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ruler", default="4096:1", help="length:per_task,... (only 4096 is available locally)")
    p.add_argument("--longbench", type=int, default=0, help="items per LongBench task")
    p.add_argument("--max-chars", type=int, default=70000, help="skip LongBench contexts longer than this (~16k tokens)")
    p.add_argument("--min-chars", type=int, default=13000)
    p.add_argument("--from", dest="src", default="", help="convert data/*.jsonl items instead (comma-separated)")
    p.add_argument("--ruler-root", default=str(EXT / "ruler"), help="dir with {L}/test-00000-of-00001.parquet")
    p.add_argument("--shuffle", action="store_true", help="shuffle item order (seeded) so partial runs are representative")
    a = p.parse_args()
    out = []
    for src in filter(None, a.src.split(",")):
        out += split_existing(src)
    if a.src:
        a.ruler = ""
    if a.ruler:
        import pyarrow.parquet as pq
    for spec in filter(None, a.ruler.split(",")):
        L, n = (int(x) for x in spec.split(":"))
        rows = pq.read_table(Path(a.ruler_root) / str(L) / "test-00000-of-00001.parquet").to_pylist()
        by = {}
        for i, r in enumerate(rows):
            by.setdefault(r["task"], []).append((i, r))
        for task in sorted(by):
            rng = random.Random(f"qa-{a.seed}-{L}-{task}")
            for i, r in rng.sample(by[task], n):
                out.append(dict(id=f"ruler-{L}-{task}-{i}", task=task, source="ruler", length_cfg=L,
                                context=r["context"], question="\n\n" + r["question"],
                                answers=answers_of(r["answer"]), metric="any" if task in RULER_PART else "all",
                                max_new_tokens=int(r["max_new_tokens"])))
    for task, (ctmpl, qtmpl) in LB.items():
        if a.longbench <= 0:
            break
        rows = [json.loads(l) for l in open(EXT / "LongBench" / "data" / f"{task}.jsonl")]
        rng = random.Random(f"qa-{a.seed}-lb-{task}")
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        picked = 0
        for i in idx:
            r = rows[i]
            if not (a.min_chars <= len(r["context"]) <= a.max_chars):
                continue
            out.append(dict(id=f"lb-{task}-{i}", task=task, source="longbench", length_cfg=0,
                            context=ctmpl.format(context=r["context"]), question=qtmpl.format(input=r["input"]),
                            answers=[str(x) for x in r["answers"]], metric="any", max_new_tokens=32))
            picked += 1
            if picked >= a.longbench:
                break
    if a.shuffle:
        random.Random(f"qa-{a.seed}-order").shuffle(out)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(out), "items ->", a.out)


if __name__ == "__main__":
    main()

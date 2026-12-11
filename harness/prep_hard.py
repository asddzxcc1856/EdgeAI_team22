"""Hard proxy set: only the task types where compression actually loses points (niah_* are ~always right and
dilute the relative score; sub8 = 95.8 on test overall but 87 on its non-niah tasks, the grader gave 87).
Samples not used in data/dev.jsonl / data/test.jsonl. Output: data/hard.jsonl
usage: python harness/prep_hard.py [ruler_per_len_task=6] [lb_per_task=8]
"""
import json
import random
import sys

sys.argv = [sys.argv[0]] + sys.argv[1:]
import prep_data as P

RULER_TASKS = ["qa_1", "qa_2", "cwe", "fwe", "niah_multikey_3", "niah_multivalue"]
LB_TASKS = ["hotpotqa_e", "2wikimqa_e", "triviaqa_e", "passage_retrieval_en_e"]


def main():
    nr = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    nl = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    used = set()
    for f in ("dev", "test", "dev_ap", "test_ap"):
        try:
            used |= {json.loads(l)["id"] for l in open(f"{P.ROOT}/data/{f}.jsonl")}
        except FileNotFoundError:
            pass
    rng = random.Random(7)
    out = []
    for L in ["4096", "8192", "16384"]:
        by = {}
        for r in P.ruler_rows(L):
            if r["task"][6:] in RULER_TASKS:
                by.setdefault(r["task"], []).append(r)
        for t in sorted(by):
            out += P.sample(by[t], nr, rng, used)
    for t in LB_TASKS:
        out += P.sample(list(P.lb_rows(t)), nl, rng, used)
    with open(f"{P.ROOT}/data/hard.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ns = [r["n_tokens"] for r in out]
    print("hard", len(ns), "tokens min/mean/max", min(ns), sum(ns) // len(ns), max(ns))


if __name__ == "__main__":
    main()

"""Build local dev / held-out sets (never touches the official test data).

Synthetic tasks re-implement the RULER task definitions (Hsieh et al., 2024,
"RULER: What's the Real Context Size of Your Long-Context Language Models?", arXiv:2404.06654):
NIAH single / multi-key / multi-value / multi-query / UUID values, variable tracking (VT) and
common-words extraction (CWE). Natural QA comes from LongBench (Bai et al., 2023,
arXiv:2308.14508; dataset THUDM/LongBench) with its prompt templates.
Prompt lengths are drawn uniformly from 4k-16k Qwen3 tokens (chat template included).

  .venv/bin/python -m harness.make_data --model Qwen/Qwen3-4B
"""

import argparse
import json
import os
import random
import zipfile

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

LO, HI = 4000, 16000

QA_MULTI = ("Answer the question based on the given passages. Only give me the answer and do not output "
            "any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on "
            "the given passages. Only give me the answer and do not output any other words.\n\n"
            "Question: {input}\nAnswer:")
LB_PROMPTS = {
    "hotpotqa": QA_MULTI,
    "2wikimqa": QA_MULTI,
    "musique": QA_MULTI,
    "multifieldqa_en": ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following "
                        "question based on the above text, only give me the answer and do not output any other "
                        "words.\n\nQuestion: {input}\nAnswer:"),
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not output any "
                 "other words. The following are some examples.\n\n{context}\n\n{input}"),
    "passage_retrieval_en": ("Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
                             "which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract."
                             "\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. "
                             "The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\n"
                             "The answer is: "),
    "passage_count": ("There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
                      "Please carefully read these paragraphs and determine how many unique paragraphs there are "
                      "after removing duplicates. In other words, how many non-repeating paragraphs are there in "
                      "total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing "
                      "duplicates. The output format should only contain the number, such as 1, 2, 3, and so on."
                      "\n\nThe final answer is: "),
    "qasper": ("You are given a scientific article and a question. Answer the question as concisely as you can, "
               "using a single phrase or sentence if possible. If the question cannot be answered based on the "
               "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
               "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n "
               "Answer the question based on the above article as concisely as you can, using a single phrase or "
               "sentence if possible. If the question cannot be answered based on the information in the article, "
               "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or "
               "\"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"),
}
LB_COUNTS = {"hotpotqa": 8, "2wikimqa": 8, "musique": 8, "multifieldqa_en": 6, "triviaqa": 6,
             "passage_retrieval_en": 6, "passage_count": 4, "qasper": 6}
SYN_COUNTS = {"niah_single": 8, "niah_multikey": 8, "niah_multivalue": 6, "niah_multiquery": 6,
              "niah_uuid": 6, "vt": 6, "cwe": 4}

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
ADJ = ("ambitious bright calm daring eager fancy gentle happy icy jolly kind lively mighty noisy odd proud "
       "quick rapid silly tame tidy upbeat vast wise young zesty brave clever dusty empty fierce grumpy "
       "hollow itchy jumpy lazy misty nervous orange polite quiet rusty shiny tiny wooden yellow").split()
NOUN = ("apple bridge candle dragon engine forest garden harbor island jacket kitten ladder meadow needle "
        "orchard pencil quartz river saddle tunnel umbrella violin window yacht zebra anchor basket castle "
        "desert feather glacier helmet insect jungle kettle lantern mirror nest oyster parrot rocket scarf").split()
SYL = "ba be bi bo bu da de di do du fa fe fi fo ka ke ki ko la le li lo lu ma me mi mo na ne ni no pa pe pi po ra re ri ro sa se si so ta te ti to va ve vi vo za ze zi zo".split()


class Builder:
    def __init__(self, tok):
        self.tok = tok

    def n_tokens(self, prompt):
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def ntok(self, text):
        return len(self.tok(text, add_special_tokens=False).input_ids)


def essay_sentences(lb_zip):
    sents = []
    with zipfile.ZipFile(lb_zip) as z:
        with z.open("data/gov_report.jsonl") as f:
            for line in f:
                ctx = json.loads(line)["context"]
                sents += [s.strip() + "." for s in ctx.replace("\n", " ").split(". ") if len(s.split()) > 3]
    return sents


def fill(b, rng, haystack, budget, inserts):
    """Concatenate haystack sentences up to ~budget tokens, inserting `inserts` at random depths in order."""
    if haystack == "noise":
        unit = NOISE
        n = max(1, budget // b.ntok(unit))
        parts = [unit] * n
    else:
        sents = b.essay
        start = rng.randrange(len(sents) - 5000)
        parts, used = [], 0
        i = start
        while used < budget:
            s = sents[i % len(sents)] + " "
            parts.append(s)
            used += max(1, len(s) // 4)  # rough; corrected by the caller's length check
            i += 1
    pos = sorted(rng.randrange(len(parts) + 1) for _ in inserts)
    for p, text in sorted(zip(pos, inserts), key=lambda x: -x[0]):
        parts.insert(p, " " + text + " ")
    return "".join(parts)


def make_synthetic(b, rng, task, target):
    hay = rng.choice(["noise", "essay"])
    key = lambda: f"{rng.choice(ADJ)}-{rng.choice(NOUN)}"
    num = lambda: str(rng.randrange(1000000, 9999999))
    uuid = lambda: "-".join("".join(rng.choice("0123456789abcdef") for _ in range(n)) for n in (8, 4, 4, 4, 12))
    needle = "One of the special magic {t} for {k} is: {v}."
    intro = "Some special magic {t} are hidden within the following text. Make sure to memorize it. I will quiz you about the {t} afterwards.\n"
    if task.startswith("niah"):
        t = "uuids" if task == "niah_uuid" else "numbers"
        val = uuid if task == "niah_uuid" else num
        keys = [key() for _ in range(4)]
        while len(set(keys)) < 4:
            keys = [key() for _ in range(4)]
        if task in ("niah_single", "niah_uuid"):
            pairs = [(keys[0], val())]
            q = f"What is the special magic {t[:-1]} for {keys[0]} mentioned in the provided text?"
            ans, metric = [pairs[0][1]], "any"
        elif task == "niah_multikey":
            pairs = [(k, val()) for k in keys]
            q = f"What is the special magic {t[:-1]} for {keys[0]} mentioned in the provided text?"
            ans, metric = [pairs[0][1]], "any"
        elif task == "niah_multivalue":
            pairs = [(keys[0], val()) for _ in range(4)]
            q = f"What are all the special magic {t} for {keys[0]} mentioned in the provided text?"
            ans, metric = [v for _, v in pairs], "all"
        else:  # multiquery
            pairs = [(k, val()) for k in keys]
            q = f"What are all the special magic {t} for {', '.join(keys[:-1])}, and {keys[-1]} mentioned in the provided text?"
            ans, metric = [v for _, v in pairs], "all"
        inserts = [needle.format(t=t, k=k, v=v) for k, v in pairs]
        rng.shuffle(inserts)
        head, tail = intro.format(t=t), "\n" + q
    elif task == "vt":
        hay = "noise"
        value = str(rng.randrange(10000, 99999))
        names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) for _ in range(10)]
        chain = [f"VAR {names[0]} = {value}."] + [f"VAR {names[i]} = VAR {names[i-1]}." for i in range(1, 5)]
        dval = str(rng.randrange(10000, 99999))
        dchain = [f"VAR {names[5]} = {dval}."] + [f"VAR {names[i]} = VAR {names[i-1]}." for i in range(6, 10)]
        inserts = chain + dchain  # fill() keeps the order of inserts only per sorted position; re-sort below
        head = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
        tail = f"\nQuestion: Find all variables that are assigned the value {value} in the text above."
        ans, metric = names[:5], "all"
    elif task == "cwe":
        words = set()
        while len(words) < 1500:
            words.add("".join(rng.choice(SYL) for _ in range(rng.randrange(2, 4))))
        words = sorted(words)
        rng.shuffle(words)
        common, rare = words[:10], words[10:]
        head = ("Below is a numbered list of words. In these words, some appear more often than others. "
                "Memorize the ones that appear most often.\n")
        tail = "\nQuestion: What are the 10 most common words in the above list?"
        base = b.n_tokens(head + tail)
        n_items = max(400, (target - base) // 5)
        for _ in range(4):
            items = [w for w in common for _ in range(30)]
            items += [rare[i % len(rare)] for i in range(max(0, n_items - len(items)))]
            rng.shuffle(items)
            prompt = head + "\n".join(f"{i+1}. {w}" for i, w in enumerate(items)) + tail
            n = b.n_tokens(prompt)
            if abs(n - target) < 0.03 * target:
                break
            n_items = int(n_items * (target - base) / max(n - base, 1))
        return prompt, common, "all", hay
    base = b.n_tokens(head + tail + " ".join(inserts))
    budget = target - base
    for _ in range(4):
        if task == "vt":
            ctx = fill_ordered(b, rng, budget, inserts)
        else:
            ctx = fill(b, rng, hay, budget, inserts)
        prompt = head + ctx + tail
        n = b.n_tokens(prompt)
        if abs(n - target) < 0.03 * target:
            break
        budget = int(budget * target / max(n, 1))
    return prompt, ans, metric, hay


def fill_ordered(b, rng, budget, inserts):
    n = max(1, budget // b.ntok(NOISE))
    parts = [NOISE] * n
    pos = sorted(rng.sample(range(n + 1), len(inserts)))
    order = inserts[:5] + inserts[5:]
    # interleave the two chains while keeping each chain's internal order
    a, c = list(inserts[:5]), list(inserts[5:])
    seq = []
    while a or c:
        pick = a if (a and (not c or rng.random() < 0.5)) else c
        seq.append(pick.pop(0))
    for p, text in sorted(zip(pos, seq), key=lambda x: -x[0]):
        parts.insert(p, " " + text + " ")
    return "".join(parts)


def truncate_middle(b, text, max_tokens):
    ids = b.tok(text, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return text
    h = max_tokens // 2
    return b.tok.decode(ids[:h]) + b.tok.decode(ids[-h:])


def longbench_rows(b, lb_zip, task, rng):
    with zipfile.ZipFile(lb_zip) as z:
        with z.open(f"data/{task}.jsonl") as f:
            rows = [json.loads(l) for l in f]
    rng.shuffle(rows)
    out = []
    for r in rows:
        tmpl = LB_PROMPTS[task]
        if not r["answers"] or max(len(a) for a in r["answers"]) > 120:
            continue
        target = rng.randrange(LO, HI)
        over = b.n_tokens(tmpl.format(context="", input=r["input"]))
        ctx = r["context"]
        if b.ntok(ctx) + over < LO:
            continue
        ctx = truncate_middle(b, ctx, target - over)
        prompt = tmpl.format(context=ctx, input=r["input"])
        n = b.n_tokens(prompt)
        if LO * 0.95 <= n <= HI:
            out.append(dict(task=task, prompt=prompt, answers=r["answers"], metric="any", n_tokens=n,
                            source=f"LongBench/{task}/{r.get('_id', '')}"))
        if len(out) >= 40:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    b = Builder(tok)
    lb_zip = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    b.essay = essay_sentences(lb_zip)
    os.makedirs(args.out, exist_ok=True)
    splits = {"dev": [], "heldout": []}
    for task, cnt in LB_COUNTS.items():
        rows = longbench_rows(b, lb_zip, task, random.Random(f"{args.seed}-{task}"))
        splits["dev"] += rows[:cnt]
        splits["heldout"] += rows[cnt:2 * cnt]
        print(task, len(rows), flush=True)
    for split, off in (("dev", 0), ("heldout", 1)):
        rng = random.Random(f"{args.seed}-syn-{off}")
        for task, cnt in SYN_COUNTS.items():
            for _ in range(cnt):
                target = rng.randrange(LO, HI)
                prompt, ans, metric, hay = make_synthetic(b, rng, task, target)
                splits[split].append(dict(task=task, prompt=prompt, answers=ans, metric=metric,
                                          n_tokens=b.n_tokens(prompt), source=f"synthetic-RULER/{hay}"))
            print(split, task, flush=True)
    for split, rows in splits.items():
        random.Random(f"{args.seed}-{split}").shuffle(rows)
        with open(os.path.join(args.out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r["id"] = f"{split}-{i:03d}-{r['task']}"
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lens = sorted(r["n_tokens"] for r in rows)
        print(split, len(rows), "tokens min/median/max", lens[0], lens[len(lens) // 2], lens[-1])


if __name__ == "__main__":
    main()

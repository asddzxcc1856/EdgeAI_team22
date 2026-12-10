"""Build the final comparison report from experiment dirs (LOCAL results, not official).

usage: python -m framework.benchmark.make_report --glob 'experiments/results/*ruler4k-*' [--out experiments/reports/final_report.md]
Sections: ranking, per-category score matrix, Pareto frontier (CR vs Performance), error/latency table,
then the static design notes. All numbers come from raw_results.jsonl; nothing is typed in by hand."""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.benchmark.ranking import rank, summarize, table


def _rows(d):
    return [json.loads(l) for l in open(Path(d) / "raw_results.jsonl")]


def category_matrix(dirs):
    cats, mat = set(), {}
    for d in dirs:
        s = summarize(Path(d))
        by = defaultdict(lambda: [0.0, 0.0])
        for r in _rows(d):
            c = r["scenario"].split("/")[-1]
            cats.add(c)
            by[c][0] += r.get("score", 0.0); by[c][1] += r.get("baseline_score", 1.0)
        mat[s["method"]] = {c: (100 * v[0] / v[1] if v[1] else float("nan")) for c, v in by.items()}
    cats = sorted(cats)
    h = "| method | " + " | ".join(cats) + " |\n|" + "---|" * (len(cats) + 1) + "\n"
    for m, v in mat.items():
        h += f"| {m} | " + " | ".join("-" if c not in v else f"{v[c]:.0f}" for c in cats) + " |\n"
    return h


def pareto(summaries):
    pts = sorted(((s["cr"], s["perf"], s["method"]) for s in summaries if s["cr"] == s["cr"]), key=lambda t: -t[0])
    front, best = [], -1.0
    for cr, perf, m in pts:                      # descending CR: keep points whose Performance beats all higher-CR points
        if perf > best:
            front.append((m, cr, perf)); best = perf
    return front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "reports" / "final_report.md"))
    ap.add_argument("--title", default="KV cache compression: local comparison")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(str(ROOT / a.glob) if not a.glob.startswith("/") else a.glob) if (Path(d) / "raw_results.jsonl").exists())
    sums = [summarize(Path(d)) for d in dirs]
    el, non = rank(sums)
    n = max((s["n"] for s in sums), default=0)
    md = f"# {a.title}\n\n> LOCAL results on real Qwen3-8B KV (n={n} questions per method). **Not official.** " \
         "Small n -> Performance has coarse granularity (one question = 100/n points); treat close calls as ties.\n\n"
    md += "## 1. Ranking (official rule: Performance >= 95 eligible; rank by CR to 2 decimals)\n\n" + table(el, True)
    md += "\n### Not eligible\n\n" + table(non, False)
    md += "\n## 2. Score by task (Performance %, per category)\n\n" + category_matrix(dirs)
    md += "\n## 3. Pareto frontier (no other method has both higher CR and higher-or-equal Performance)\n\n"
    md += "| method | CR | Performance |\n|---|---|---|\n" + "".join(f"| {m} | {cr:.2f} | {p:.1f} |\n" for m, cr, p in pareto(sums))
    design = ROOT / "experiments" / "reports" / "design_notes.md"
    if design.exists():
        md += "\n---\n\n" + design.read_text()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md[: md.index("## 3.") + 600])


if __name__ == "__main__":
    main()

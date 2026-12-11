"""Rank methods under the official local rules (results are LOCAL, not official):
 - Performance = 100 * sum(compressed scores)/sum(baseline scores); < 95 -> not eligible
 - eligible methods ranked by compression ratio (2 decimals), ties by higher Performance
 - hard limits: runtime <= 60 s/sample, serialized <= 2x original.
usage: python -m framework.benchmark.ranking <experiment_dir>... [--out experiments/reports/ranking.md]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.evaluation.compression import compression_ratio
from framework.evaluation.generation import official_performance


def summarize(d: Path) -> dict:
    cfg = json.loads((d / "config.json").read_text())["config"]
    rows = [json.loads(l) for l in open(d / "raw_results.jsonl")]
    ok = [r for r in rows if r["status"] == "success" and "score" in r]
    bad = len(rows) - len(ok)
    def mean(f):    # tensor-level metrics are undefined for variable-length (real eviction) outputs -> NaN
        v = []
        for r in ok:
            try:
                v.append(f(r))
            except (KeyError, TypeError):
                pass
        return sum(v) / len(v) if v else float("nan")
    bench = f"{cfg.get('source', 'files')}-L{'+'.join(map(str, cfg.get('lengths', [])))}-p{cfg.get('per_task', '')}-s{cfg.get('seed', '')}-c{cfg.get('cap_new_tokens')}" \
        if cfg.get("source", "files") != "files" else f"files-{cfg.get('split', '')}"
    s = {"method": cfg["method"].replace("registry:", ""), "dir": d.name, "n": len(rows), "n_fail": bad, "bench": bench}
    if not ok:
        return dict(s, cr=float("nan"), perf=0.0, eligible=False)
    s.update(
        cr=compression_ratio([r["original_bytes"] for r in ok], [r["serialized_bytes"] for r in ok]),
        perf=official_performance([r["score"] for r in ok], [r["baseline_score"] for r in ok]) if bad == 0
        else official_performance([r["score"] for r in ok] + [0] * bad, [r["baseline_score"] for r in ok] + [1] * bad),
        key_rel=mean(lambda r: r["reconstruction"]["key"]["rel_err"]),
        val_rel=mean(lambda r: r["reconstruction"]["value"]["rel_err"]),
        attn_rel=mean(lambda r: r["attention"]["out_rel_err"]), attn_kl=mean(lambda r: r["attention"]["attn_kl"]),
        top1=mean(lambda r: r["logits"]["top1_agree"]), agree=mean(lambda r: float(r["agrees_with_baseline"])),
        comp_s=mean(lambda r: r["compress_s"]), e2e_max=max(r["end_to_end_s"] for r in ok),
        viol=sum(1 for r in ok if r["violations"]))
    s["eligible"] = s["perf"] >= 95 and s["viol"] == 0 and bad == 0
    return s


def rank(summaries):
    el = sorted([s for s in summaries if s["eligible"]], key=lambda s: (-round(s["cr"], 2), -s["perf"]))
    non = sorted([s for s in summaries if not s["eligible"]], key=lambda s: -s["perf"])
    return el, non


def table(rows, ranked):
    f = lambda x: "-" if x is None else f"{x:.4g}"
    h = "| " + ("# | " if ranked else "") + "method | CR | Performance | key rel err | value rel err | attn out rel err | attn KL | top1 agree | compress s | max e2e s | n(fail) |\n"
    h += "|" + "---|" * (11 if ranked else 10) + "\n"
    for i, s in enumerate(rows, 1):
        h += ("| %d " % i if ranked else "") + f"| {s['method']} | {s['cr']:.2f} | {s['perf']:.1f} | " + " | ".join(
            f(s.get(k)) for k in ("key_rel", "val_rel", "attn_rel", "attn_kl", "top1", "comp_s", "e2e_max")) + f" | {s['n']}({s['n_fail']}) |\n"
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "reports" / "ranking.md"))
    a = ap.parse_args()
    el, non = rank([summarize(Path(d)) for d in a.dirs])
    md = ("# Local ranking (real Qwen3-8B KV, local protocol -- NOT official)\n\n"
          "## Eligible (Performance >= 95), ranked by compression ratio\n\n" + table(el, True) +
          "\n## Not eligible (Performance < 95 or violations), by Performance\n\n" + table(non, False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()

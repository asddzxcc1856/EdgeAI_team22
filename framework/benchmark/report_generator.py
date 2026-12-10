"""Aggregate raw_results.jsonl -> aggregated.json + report.md (local synthetic results, NOT official)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from framework.evaluation.compression import compression_ratio


def load(dir_):
    return [json.loads(l) for l in open(Path(dir_) / "raw_results.jsonl")]


def _agg(rows):
    ok = [r for r in rows if r["status"] == "success"]
    out = {"n": len(rows), "n_success": len(ok)}
    if not ok:
        return out
    mean = lambda f: sum(f(r) for r in ok) / len(ok)
    out.update({
        "compression_ratio": compression_ratio([r["original_bytes"] for r in ok], [r["serialized_bytes"] for r in ok]),
        "key_rel_err": mean(lambda r: r["reconstruction"]["key"]["rel_err"]),
        "value_rel_err": mean(lambda r: r["reconstruction"]["value"]["rel_err"]),
        "attn_out_rel_err": mean(lambda r: r["attention"]["out_rel_err"]),
        "attn_kl": mean(lambda r: r["attention"]["attn_kl"]),
        "compress_s": mean(lambda r: r["compress_s"]),
        "decompress_s": mean(lambda r: r["decompress_s"]),
        "serialize_s": mean(lambda r: r["serialize_s"]),
        "end_to_end_s": mean(lambda r: r["end_to_end_s"]),
        "max_end_to_end_s": max(r["end_to_end_s"] for r in ok),
        "gpu_peak_mb": max(r["gpu_peak_mb"] for r in ok),
        "n_violations": sum(1 for r in ok if r["violations"]),
    })
    return out


def aggregate(rows):
    res = {"overall": _agg(rows), "by_scenario": {}, "by_seq_len": {}, "failures": []}
    for key, name in (("scenario", "by_scenario"), ("seq_len", "by_seq_len")):
        g = defaultdict(list)
        for r in rows:
            g[r[key]].append(r)
        res[name] = {str(k): _agg(v) for k, v in sorted(g.items())}
    res["failures"] = [{"sample_id": r["sample_id"], "seed": r["seed"], "scenario": r["scenario"],
                        "seq_len": r["seq_len"], "category": r["failure"], "detail": r.get("detail", "")[-300:]}
                       for r in rows if r["status"] != "success"]
    return res


def _table(d):
    cols = ["n_success", "compression_ratio", "key_rel_err", "value_rel_err", "attn_out_rel_err",
            "attn_kl", "compress_s", "decompress_s", "end_to_end_s"]
    f = lambda x: "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))
    s = "| group | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    for k, v in d.items():
        s += f"| {k} | " + " | ".join(f(v.get(c)) for c in cols) + " |\n"
    return s


def report(dir_) -> str:
    dir_ = Path(dir_)
    agg = aggregate(load(dir_))
    (dir_ / "aggregated.json").write_text(json.dumps(agg, indent=1))
    md = (f"# Report {dir_.name}\n\n> Local synthetic benchmark (tensor/attention level). Not an official result.\n\n"
          "## Overall\n\n" + _table({"all": agg["overall"]}) +
          "\n## By scenario\n\n" + _table(agg["by_scenario"]) +
          "\n## By seq_len\n\n" + _table(agg["by_seq_len"]))
    if agg["failures"]:
        md += "\n## Failures\n\n" + "\n".join(
            f"- {f['sample_id']} seed={f['seed']} {f['scenario']} T={f['seq_len']}: **{f['category']}** {f['detail']}"
            for f in agg["failures"]) + "\n"
    (dir_ / "report.md").write_text(md)
    return md

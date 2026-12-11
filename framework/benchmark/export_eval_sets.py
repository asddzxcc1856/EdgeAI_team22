"""Publish exactly which dataset rows every LOCAL evaluation used.
usage: python -m framework.benchmark.export_eval_sets [--out experiments/reports/eval_sets]
Reads experiments/results/*/{config.json,raw_results.jsonl}; a sample id is `<source>-<length>-<task>-<row>` (RULER, row = row index of
the KVPress `simonjegou/ruler` parquet of that length) or `longbench-<task>-<row>` (row = row index of the LongBench task split).
Writes <out>.json (machine readable) and <out>.md (human readable)."""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments/reports/eval_sets"))
    a = ap.parse_args()
    sets = {}
    for d in sorted(glob.glob(str(ROOT / "experiments/results/*"))):
        cfgp, rawp = Path(d, "config.json"), Path(d, "raw_results.jsonl")
        if not (cfgp.exists() and rawp.exists()):
            continue
        c = json.loads(cfgp.read_text())["config"]
        if c.get("source", "files") not in ("ruler", "longbench"):
            continue
        key = json.dumps({k: c.get(k) for k in ("tag", "source", "lengths", "per_task", "tasks", "seed", "cap_new_tokens")}, sort_keys=True)
        s = sets.setdefault(key, {"config": json.loads(key), "methods": set(), "samples": {}})
        s["methods"].add(c["method"].replace("registry:", ""))
        for line in rawp.read_text().splitlines():
            r = json.loads(line)
            s["samples"].setdefault(r["sample_id"], r.get("seq_len"))
    out = []
    for s in sets.values():
        rows = []
        for sid, n in sorted(s["samples"].items()):
            p = sid.split("-")
            if p[0] == "ruler":
                rows.append({"sample_id": sid, "dataset": "RULER (KVPress simonjegou/ruler)", "length_cfg": int(p[1]), "task": "-".join(p[2:-1]), "row": int(p[-1]), "tokens": n})
            else:
                rows.append({"sample_id": sid, "dataset": "LongBench", "task": "-".join(p[1:-1]), "row": int(p[-1]), "tokens": n})
        out.append({"config": s["config"], "n_samples": len(rows), "methods": sorted(s["methods"]), "samples": rows})
    out.sort(key=lambda x: (x["config"]["tag"] or "", x["config"]["seed"] or 0))
    Path(a.out + ".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    md = ["# Local evaluation sets (which dataset rows were used)", "",
          "Local stand-in evaluations only (not the official leaderboard set). `row` = index into the dataset split; reproduce with the shown",
          "`--source/--lengths/--per-task/--seed/--tasks` flags of `python -m framework.benchmark.real_runner` (LongBench runs may also have used the env var `MAX_TOK` to drop over-long rows).", ""]
    for e in out:
        c = e["config"]
        md += [f"## `{c['tag']}` — {c['source']}, lengths {c['lengths']}, per-task {c['per_task']}, seed {c['seed']}, tasks {c['tasks'] or 'all'}, cap {c['cap_new_tokens']} new tokens",
               f"{e['n_samples']} samples; evaluated methods ({len(e['methods'])}): {', '.join(e['methods'])}", "",
               "| task | length cfg | row index | sample id | tokens |", "|---|---|---|---|---|"]
        md += [f"| {r['task']} | {r.get('length_cfg', '-')} | {r['row']} | `{r['sample_id']}` | {r['tokens']} |" for r in e["samples"]]
        md.append("")
    Path(a.out + ".md").write_text("\n".join(md))
    print(f"{len(out)} evaluation sets, {sum(e['n_samples'] for e in out)} sample entries -> {a.out}.md/.json")


if __name__ == "__main__":
    main()

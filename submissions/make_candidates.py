"""Rebuild submissions/candidates/<method>/ from evaluation results.
usage: python submissions/make_candidates.py <tag-substring> [--min-perf 0]
For every registry method that has results under experiments/results/*<tag>* and can be flattened into a single
compress.py (own methods + KVTC; official adapters cannot), writes compress.py (+ assets.pt for KVTC, git-ignored)
and an empty marker file named {CR}_{Performance} (success rows of the NEWEST run of that method)."""
import glob
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submissions"))
from build_submission import build  # noqa: E402
from methods.registry import CONFIGS, KVTC, XKV  # noqa: E402

tag = sys.argv[1]
out_root = ROOT / "submissions" / "candidates"
shutil.rmtree(out_root, ignore_errors=True)
newest = {}
for d in sorted(glob.glob(str(ROOT / f"experiments/results/*{tag}*"))):
    newest[d.split(tag)[-1]] = d
for name, d in sorted(newest.items()):
    if name not in CONFIGS and name not in XKV and name not in KVTC:
        continue
    rows = [json.loads(l) for l in open(d + "/raw_results.jsonl")]
    s = [r for r in rows if r["status"] == "success"]
    if not s or any(len(e) != 2 for e in []):
        continue
    cr = sum(r["original_bytes"] for r in s) / sum(r["serialized_bytes"] for r in s)
    perf = 100 * sum(r["score"] for r in s) / max(1e-9, sum(r["baseline_score"] for r in s))
    out = out_root / name
    try:
        build(name, out)
    except Exception as e:  # variable-length / mask methods may not be flattenable
        print("skip", name, e)
        shutil.rmtree(out, ignore_errors=True)
        continue
    (out / f"{cr:.2f}_{perf:.1f}").touch()
    print(f"{name:26s} {cr:6.2f}_{perf:5.1f}")

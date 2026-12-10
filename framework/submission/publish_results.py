"""Publish locally-run experiment results onto the leaderboard (same page as uploads).

  python -m framework.submission.publish_results --member host --glob 'experiments/results/*ruler4k-*'
Only experiments run on the CURRENT benchmark are ranked together; others appear under 'other benchmark'.
Re-publishing the same experiment dir replaces its entry (idempotent)."""
import argparse
import glob
import time
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.benchmark.ranking import summarize
from framework.submission import store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default="host")
    ap.add_argument("--glob", required=True)
    a = ap.parse_args()
    n = 0
    for d in sorted(glob.glob(str(ROOT / a.glob))):
        if not (Path(d) / "raw_results.jsonl").exists():
            continue
        s = summarize(Path(d))
        if s["n"] == 0:
            continue
        store.add_leaderboard(dict(s, id=f"{a.member}-{Path(d).name}", member=a.member, name=s["method"], finished=time.time()))
        n += 1
        print(f"published {s['method']:22s} bench={s['bench']} CR={s['cr']:.2f} perf={s['perf']:.1f} eligible={s['eligible']}")
    print(f"{n} entries")


if __name__ == "__main__":
    main()

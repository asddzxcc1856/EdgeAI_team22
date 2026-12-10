"""Rank several local results together (each is a leaderboard/local_*.json written by local_test).

  scripts/compare_results.sh a.json b.json ...      (or a directory of json files)
Only results with the SAME benchmark key are comparable; others are listed separately."""
import json
import sys
from pathlib import Path

from framework.benchmark.ranking import rank, table


def main():
    files = []
    for p in sys.argv[1:] or ["leaderboard"]:
        p = Path(p)
        files += sorted(p.glob("local_*.json")) if p.is_dir() else [p]
    entries = [json.loads(f.read_text()) for f in files]
    by = {}
    for e in entries:
        by.setdefault(e.get("bench", "?"), []).append(e)
    for bench, es in by.items():
        el, non = rank(es)
        print(f"\n## benchmark {bench}  ({len(es)} results)\n\n### Eligible (Performance >= 95), by CR\n\n{table(el, True)}\n### Not eligible\n\n{table(non, False)}")
    if len(by) > 1:
        print("NOTE: results from different benchmarks are NOT comparable with each other.")


if __name__ == "__main__":
    main()

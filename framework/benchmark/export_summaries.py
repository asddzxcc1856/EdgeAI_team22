"""Turn finished experiment dirs into leaderboard/local_<method>.json (same format local_test writes).

  scripts/export_summaries.sh --author host --glob 'experiments/results/*ruler4k-*'"""
import argparse
import glob
import json
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.benchmark.ranking import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--author", default="host")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    out = ROOT / "leaderboard"; out.mkdir(exist_ok=True)
    for d in sorted(glob.glob(str(ROOT / a.glob))):
        if not (Path(d) / "raw_results.jsonl").exists():
            continue
        s = summarize(Path(d))
        if not s["n"]:
            continue
        cfg = json.loads((Path(d) / "config.json").read_text())
        s.update(author=a.author, id=f"{a.author}-{s['method']}", results_dir=d,
                 hardware={"torch": cfg.get("torch"), "python": cfg.get("python"), "cuda": cfg.get("cuda_available")})
        (out / f"local_{a.prefix}{s['method']}.json").write_text(json.dumps(s, indent=1))
        print(f"exported {s['method']:22s} bench={s['bench']} CR={s['cr']:.2f} perf={s['perf']:.1f}")


if __name__ == "__main__":
    main()

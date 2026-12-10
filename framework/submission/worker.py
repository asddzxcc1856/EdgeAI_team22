"""Evaluation worker: takes queued submissions one at a time (single GPU) and runs
 1) synthetic smoke test (interface, shapes, separate-process decompress, edge-ish data)
 2) real Qwen3-8B KV benchmark on the calibration set -> ranking summary -> leaderboard
Each stage runs in a subprocess with a timeout; submitted code never runs inside the worker itself.

  python -m framework.submission.worker [--max-gpu-gib 8] [--once]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.benchmark import sandbox
from framework.benchmark.ranking import summarize
from framework.submission import store
from framework.submission.benchmark_config import runner_args

PY = sys.executable


def _run(cmd, timeout, log: Path):
    with open(log, "w") as f:
        try:
            p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                               env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write(f"\nTIMEOUT after {timeout}s\n")
            return 124


def process_one(sid: str, max_gpu_gib=8.0, real_timeout=3600, smoke_timeout=900,
                runner=_run) -> dict:
    d = store.INBOX / sid
    if runner is _run and not sandbox.available():
        return store.set_meta(sid, status="failed", note="sandbox (bwrap) unavailable: refusing to execute uploaded code")
    meta = store.set_meta(sid, status="running", started=time.time())
    py = str(d / "compress.py")
    # stage 1: synthetic smoke (CPU, small)
    rc = runner([PY, "-m", "framework.benchmark.benchmark_runner", "--method", py, "--n", "3", "--seq-lens", "512",
                 "--layers", "0", "17", "35", "--name", f"smoke-{sid}", "--isolate"], smoke_timeout, d / "smoke.log")
    smoke_txt = (d / "smoke.log").read_text() if (d / "smoke.log").exists() else ""
    if rc != 0 or "Failures" in smoke_txt:
        return store.set_meta(sid, status="failed", note="synthetic smoke test failed -- see smoke.log", finished=time.time())
    # stage 2: real-model benchmark
    rc = runner([PY, "-m", "framework.benchmark.real_runner", "--methods", py, *runner_args(), "--device", "cpu",
                 "--max-gpu-gib", str(max_gpu_gib), "--tag", f"sub-{sid}-", "--isolate"], real_timeout, d / "real.log")
    txt = (d / "real.log").read_text() if (d / "real.log").exists() else ""
    dirs = [l.strip() for l in txt.splitlines() if l.strip().startswith(str(ROOT / "experiments" / "results"))]
    if rc != 0 or not dirs:
        return store.set_meta(sid, status="failed", note=f"real-model run failed (rc={rc}) -- see real.log", finished=time.time())
    s = summarize(Path(dirs[-1]))
    entry = dict(s, id=sid, member=meta["member"], name=meta["name"], finished=time.time())
    store.add_leaderboard(entry)
    note = f"CR={s['cr']:.2f} Performance={s['perf']:.1f} eligible={s['eligible']}"
    return store.set_meta(sid, status="done", note=note, finished=time.time(), result_dir=dirs[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpu-gib", type=float, default=8.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll", type=int, default=10)
    a = ap.parse_args()
    while True:
        sid = store.next_queued()
        if sid:
            print("processing", sid, flush=True)
            print(json.dumps(process_one(sid, a.max_gpu_gib)), flush=True)
        elif a.once:
            return
        else:
            time.sleep(a.poll)


if __name__ == "__main__":
    main()

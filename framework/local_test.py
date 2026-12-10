"""One-command LOCAL test of a compress.py on your own machine.

  scripts/test_method.sh path/to/compress.py [--name my_method] [--quick]

Steps: (1) competition-rule lint  (2) synthetic smoke test incl. separate-process decompress
       (3) real Qwen3-8B benchmark on the SHARED benchmark (see framework/submission/benchmark_config.py)
Writes leaderboard/local_<name>.json -- commit+push that file so everyone's results can be ranked together
(scripts/compare_results.sh). Everything is LOCAL; nothing is uploaded; results are not official."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from framework.benchmark.experiment_manager import ROOT
from framework.benchmark.ranking import summarize
from framework.submission import policy
from framework.submission.benchmark_config import bench_key, runner_args


def auto_gpu_gib(requested):
    if requested is not None:
        return requested
    if not torch.cuda.is_available():
        return None
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    return None if free >= 22 else max(2.0, round(free - 6.0, 1))     # leave room for KV + activations


def run(cmd, log: Path):
    print("  $", " ".join(map(str, cmd[2:6])), "...", flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    return p.returncode, log.read_text()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", help="path to compress.py (assets.pt next to it is picked up if present)")
    ap.add_argument("--name")
    ap.add_argument("--author", default="")
    ap.add_argument("--max-gpu-gib", type=float, help="GPU GiB for the model; the rest is offloaded to CPU (default: auto)")
    ap.add_argument("--quick", action="store_true", help="lint + smoke only (no Qwen3-8B)")
    ap.add_argument("--isolate", action="store_true", help="run your code in a bwrap sandbox (Linux)")
    ap.add_argument("--skip-lint", action="store_true")
    a = ap.parse_args()
    method = Path(a.method).resolve()
    name = a.name or method.parent.name or method.stem
    logs = ROOT / "experiments" / "logs"; logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    print(f"[1/3] lint {method}")
    problems = policy.check_source(method.read_text())
    if problems and not a.skip_lint:
        print("  FAILED (competition rules):\n   - " + "\n   - ".join(problems)); sys.exit(2)
    print("  ok" if not problems else "  warnings ignored: " + "; ".join(problems))
    assets = method.parent / "assets.pt"
    if assets.exists() and assets.stat().st_size > policy.MAX_ASSETS_BYTES:
        print("  FAILED: assets.pt larger than 100 MiB"); sys.exit(2)

    print("[2/3] synthetic smoke test (separate-process decompress)")
    cmd = [sys.executable, "-m", "framework.benchmark.benchmark_runner", "--method", str(method), "--n", "3",
           "--seq-lens", "512", "--layers", "0", "17", "35", "--name", f"smoke-{name}-{stamp}"] + (["--isolate"] if a.isolate else [])
    rc, out = run(cmd, logs / f"smoke-{name}-{stamp}.log")
    if rc != 0 or "Failures" in out:
        print("  FAILED -- see", logs / f"smoke-{name}-{stamp}.log"); print(out[-1500:]); sys.exit(3)
    print("  ok")
    if a.quick:
        return

    print(f"[3/3] real Qwen3-8B benchmark: {bench_key()}")
    if not torch.cuda.is_available():
        print("  WARNING: no CUDA GPU -> running the 8B model on CPU (slow, needs ~20 GB RAM)")
    gib = auto_gpu_gib(a.max_gpu_gib)
    cmd = [sys.executable, "-m", "framework.benchmark.real_runner", "--methods", str(method), *runner_args(),
           "--device", "cpu", "--tag", f"local-{name}-"] + (["--max-gpu-gib", str(gib)] if gib else []) + (["--isolate"] if a.isolate else [])
    rc, out = run(cmd, logs / f"real-{name}-{stamp}.log")
    dirs = [l.strip() for l in out.splitlines() if l.strip().startswith(str(ROOT / "experiments" / "results"))]
    if rc != 0 or not dirs:
        print("  FAILED -- see", logs / f"real-{name}-{stamp}.log"); print(out[-1500:]); sys.exit(4)
    s = summarize(Path(dirs[-1]))
    s.update(method=name, author=a.author, bench=bench_key(), id=f"{name}-{stamp}",
             hardware={"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                       "torch": torch.__version__, "python": platform.python_version(), "max_gpu_gib": gib},
             results_dir=dirs[-1])
    rep = ROOT / "leaderboard"; rep.mkdir(parents=True, exist_ok=True)
    (rep / f"local_{name}.json").write_text(json.dumps(s, indent=1))
    print(f"\n  CR={s['cr']:.2f}  Performance={s['perf']:.1f}  eligible(>=95)={s['eligible']}  "
          f"attn_out_rel_err={s.get('attn_rel', float('nan')):.3g}  max_e2e={s.get('e2e_max', float('nan')):.1f}s  fail={s['n_fail']}/{s['n']}")
    print(f"  saved {rep / ('local_' + name + '.json')}  (git add it and push to be ranked with others)")


if __name__ == "__main__":
    main()

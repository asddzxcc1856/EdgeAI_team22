#!/bin/bash

set -euo pipefail

cd ~/EdgeAI_team22

METHOD="${1:-kvtc12}"

CUDA_VISIBLE_DEVICES="" bash scripts/test_method.sh \
    "submissions/$METHOD/compress.py" \
    --name "$METHOD" \
    --author 1mmhg \
    --quick

export PYTHONPATH="$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python -u - "$METHOD" <<'PY'
import os
import sys
import time
import json
import platform
import subprocess
from pathlib import Path

import torch

from framework.local_test import ROOT, run
from framework.benchmark.ranking import summarize
from framework.submission.benchmark_config import bench_key, runner_args

name = sys.argv[1]
method = ROOT / "submissions" / name / "compress.py"
logs = ROOT / "experiments" / "logs"
logs.mkdir(parents=True, exist_ok=True)

def wait_gpu():
    while True:
        output = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"
        ], text=True)

        for line in output.strip().splitlines():
            gpu, free, used, util = map(int, line.split(","))

            if gpu in (0, 1) and free >= 22528 and used <= 128 and util <= 5:
                return gpu

        print(f"{time.ctime()}: Waiting for an empty GPU...", flush=True)
        time.sleep(2)

while True:
    gpu = wait_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    print(f"{time.ctime()}: GPU {gpu} is available.")
    print(f"Testing {name} without CPU offloading")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = logs / f"real-{name}-{stamp}.log"

    cmd = [
        sys.executable,
        "-m", "framework.benchmark.real_runner",
        "--methods", str(method),
        *runner_args(),
        "--device", "cpu",
        "--tag", f"local-{name}-"
    ]

    print(f"Log: {log}", flush=True)
    rc, out = run(cmd, log)

    dirs = [
        line.strip() for line in out.splitlines()
        if line.strip().startswith(
            str(ROOT / "experiments" / "results")
        )
    ]

    if rc != 0 or not dirs:
        if "out of memory" in out.lower():
            print("CUDA OOM. Returning to GPU waiting loop.")
            time.sleep(30)
            continue

        print(out[-2000:])
        print(f"Benchmark failed. See {log}")
        sys.exit(4)

    s = summarize(Path(dirs[-1]))

    s.update(
        method=name,
        author="1mmhg",
        bench=bench_key(),
        id=f"{name}-{stamp}",
        hardware={
            "gpu": "NVIDIA GeForce RTX 3090 Ti",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "max_gpu_gib": None
        },
        results_dir=dirs[-1]
    )

    rep = ROOT / "leaderboard"
    rep.mkdir(parents=True, exist_ok=True)
    dest = rep / f"local_{name}.json"
    dest.write_text(json.dumps(s, indent=1))

    print(json.dumps(s, indent=2))
    print(f"Saved: {dest}")
    sys.exit(0)

PY

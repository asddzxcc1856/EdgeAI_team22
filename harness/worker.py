"""Long-lived GPU worker: load Qwen3-8B once, then run queued kvbench jobs.

Queue a job:  echo '--method methods/x/compress.py --out results/x_dev.jsonl' > queue/<prio>_<name>.job
Jobs are picked in sorted filename order. Stop the worker: touch queue/STOP_<workername> (or queue/STOP_ALL).
"""
import glob
import os
import shlex
import sys
import time
import traceback
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kvbench  # noqa: E402

ROOT = kvbench.ROOT
name = sys.argv[1]
idle_limit = float(sys.argv[2]) if len(sys.argv) > 2 else 3600
os.makedirs(f"{ROOT}/queue/running", exist_ok=True)
os.makedirs(f"{ROOT}/queue/done", exist_ok=True)
model_path = os.environ.get("QWEN_PATH", f"{ROOT}/models/Qwen3-8B")
t = time.time()
model, tok = kvbench.load_model(model_path)
print(f"[{name}] model loaded in {time.time() - t:.0f}s from {model_path}", flush=True)
last = time.time()
while True:
    if os.path.exists(f"{ROOT}/queue/STOP_{name}") or os.path.exists(f"{ROOT}/queue/STOP_ALL"):
        print(f"[{name}] stop file seen", flush=True)
        break
    jobs = sorted(glob.glob(f"{ROOT}/queue/*.job"))
    job = None
    for j in jobs:
        dst = f"{ROOT}/queue/running/{os.path.basename(j)}.{name}"
        try:
            os.rename(j, dst)
            job = dst
            break
        except OSError:
            continue
    if job is None:
        if time.time() - last > idle_limit:
            print(f"[{name}] idle limit reached", flush=True)
            break
        time.sleep(5)
        continue
    argv = shlex.split(open(job).read())
    print(f"[{name}] START {os.path.basename(job)}: {argv}", flush=True)
    t = time.time()
    status = "ok"
    try:
        importlib.reload(kvbench)
        args = kvbench.make_parser().parse_args(argv)
        kvbench.run(args, model, tok)
    except (Exception, SystemExit):
        traceback.print_exc()
        status = "fail"
    print(f"[{name}] END {os.path.basename(job)} status={status} {time.time() - t:.0f}s", flush=True)
    if status == "fail":  # a dead CUDA context fails every later job in 0 s: give the job back and exit
        try:
            import torch
            (torch.ones(1, device="cuda") + 1).item()
            torch.cuda.synchronize()
        except Exception:
            print(f"[{name}] CUDA context broken -> mark job cudafail and exit", flush=True)
            os.rename(job, f"{ROOT}/queue/done/{os.path.basename(job)}.cudafail")
            break
    os.rename(job, f"{ROOT}/queue/done/{os.path.basename(job)}.{status}")
    last = time.time()

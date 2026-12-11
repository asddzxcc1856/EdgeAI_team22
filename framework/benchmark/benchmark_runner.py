"""Unified benchmark runner (same protocol for every method).

Per sample: generate KV -> compress (in this process) -> torch.save to file (measured bytes)
-> decompress in a SEPARATE python process -> validate -> tensor + attention metrics.

usage: python -m framework.benchmark.benchmark_runner --method compress.py --n 20 --layers 0 17 35
"""
from __future__ import annotations

import os
import argparse
import copy
import shutil
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from framework.benchmark.experiment_manager import Experiment, ROOT
from framework.benchmark.method_loader import load_compressor_class
from framework.data_generator import build_specs, generate_sample
from framework.evaluation import compression as C
from framework.evaluation.numerical import attention_metrics
from framework.evaluation.reconstruction import kv_reconstruction
from framework.evaluation.runtime import StageTimer, cpu_peak_rss_mb, gpu_peak_mb, reset_gpu_peak
from framework.evaluation.serialization import kv_nbytes, serialize


def validate_output(orig_kv, out):
    """-> (failure_category or None, detail)"""
    if not isinstance(out, (list, tuple)) or len(out) != len(orig_kv):
        return "bad_structure", f"expected list of {len(orig_kv)} layers"
    for i, ((k, v), pair) in enumerate(zip(orig_kv, out)):
        if not isinstance(pair, (list, tuple)) or len(pair) not in (2, 3):
            return "bad_structure", f"layer {i}: not a (k, v[, mask]) tuple"
        for name, a, b in (("key", k, pair[0]), ("value", v, pair[1])):
            if b.dim() != 4 or b.shape[:2] != a.shape[:2] or b.shape[3] != a.shape[3] or not (1 <= b.shape[2] <= a.shape[2]):
                return "shape_mismatch", f"layer {i} {name}: {tuple(a.shape)} vs {tuple(b.shape)}"
            if b.dtype != a.dtype:
                return "dtype_mismatch", f"layer {i} {name}: {a.dtype} vs {b.dtype}"
        if pair[0].shape != pair[1].shape:
            return "shape_mismatch", f"layer {i}: key/value length differ"
    return None, ""


def _run_worker(module, args, workdir: Path, isolate: bool, timeout=1200):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    if isolate:
        from framework.benchmark import sandbox
        cmd = sandbox.wrap(cmd, workdir)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def evaluate_kv(method_path, kv, queries, info, device, tmp: Path, rec: dict, isolate: bool = False, observe=None, ctor=(None, None)):
    """Core protocol shared by synthetic and real-model runs.
    isolate=False: compress runs in this process (fast; for trusted methods).
    isolate=True : compress AND decompress each run in a separate bubblewrap-sandboxed process
                   (no network/home/datasets) -- required for untrusted uploads.
    Fills `rec`; returns the restored KV (list of (k, v)) or None on failure."""
    timer = StageTimer()
    rec.setdefault("status", "success"); rec.setdefault("failure", None)
    try:
        rec["original_bytes"] = kv_nbytes(kv)
        src, dst = tmp / "c.pt", tmp / "d.pt"
        if isolate:
            if str(method_path).startswith("registry:"):
                raise ValueError("isolate requires a compress.py file path")
            shutil.copy(method_path, tmp / "method.py")
            for extra in Path(method_path).parent.glob("assets.pt"):
                shutil.copy(extra, tmp / "assets.pt")
            mp = str(tmp / "method.py")
            torch.save({"kv": [(k.cpu(), v.cpu()) for k, v in kv], "queries": [q.cpu() for q in queries], "info": info}, tmp / "in.pt")
            t = time.perf_counter()
            p = _run_worker("framework.benchmark.compress_worker", [mp, tmp / "in.pt", src, "cpu"], tmp, True)
            (tmp / "in.pt").unlink(missing_ok=True)
            if p.returncode != 0:
                rec.update(status="failure", failure="compress_process_error", detail=(p.stderr or p.stdout)[-2000:])
                return None
            cw = json.loads(p.stdout.strip().splitlines()[-1])
            timer.stages.update(init=cw["init_s"], compress=cw["compress_s"], serialize=cw["serialize_s"])
            rec["compress_worker_wall_s"] = time.perf_counter() - t
            rec["serialized_bytes"] = src.stat().st_size
            rec["cpu_peak_mb"] = cw["cpu_peak_mb"]
        else:
            mp = str(method_path)
            cls = load_compressor_class(method_path)
            reset_gpu_peak()
            with timer.stage("init"):
                comp = cls(*ctor)
            if observe is not None and hasattr(comp, "observe_prefill"):
                observe(comp)                      # prefill replay feeding observe_prefill (not part of compress time)
            with timer.stage("compress"):
                compressed = comp.compress(copy.deepcopy(kv), queries, info)
            with timer.stage("serialize"):
                data = serialize(compressed)
            rec["serialized_bytes"] = len(data)
            src.write_bytes(data)
        t = time.perf_counter()
        p = _run_worker("framework.benchmark.worker", [mp, src, dst, "cpu" if (isolate or os.environ.get("WORKER_CPU")) else device], tmp, isolate)
        rec["worker_wall_s"] = time.perf_counter() - t
        if p.returncode != 0:
            rec.update(status="failure", failure="decompress_process_error", detail=p.stderr[-2000:])
            return None
        w = json.loads(p.stdout.strip().splitlines()[-1])
        rec.update({f"worker_{k}": v for k, v in w.items()})
        out = torch.load(dst, map_location=device, weights_only=False)
        cat, detail = validate_output(kv, out)
        if cat:
            rec.update(status="failure", failure=cat, detail=detail)
            return None
        md = "cuda" if torch.cuda.is_available() else None   # metric device only; values identical
        if all(tuple(o[0].shape) == tuple(k.shape) for o, (k, _) in zip(out, kv)):
            rec["reconstruction"] = kv_reconstruction(kv, out, md)
            rec["attention"] = attention_metrics(queries, kv, out, md)
        else:   # variable-length output (real eviction): positionwise tensor metrics undefined
            rec["reconstruction"], rec["attention"] = {"per_layer": []}, {}
        rec["compress_s"] = timer.stages["compress"]
        rec["serialize_s"] = timer.stages["serialize"]
        rec["decompress_s"] = w["decompress_s"]
        # end-to-end = init + compress + serialize + (separate-process decompress incl. startup & load)
        rec["end_to_end_s"] = timer.stages["init"] + timer.stages["compress"] + timer.stages["serialize"] + rec["worker_wall_s"]
        rec["gpu_peak_mb"] = gpu_peak_mb(); rec["cpu_peak_mb"] = max(cpu_peak_rss_mb(), rec.get("cpu_peak_mb", 0))
        rec["violations"] = C.sample_violations(rec["original_bytes"], rec["serialized_bytes"], rec["end_to_end_s"])
        rec["isolated"] = isolate
        return out
    except subprocess.TimeoutExpired:
        rec.update(status="failure", failure="timeout")
        return None
    except Exception:
        rec.update(status="failure", failure="exception", detail=traceback.format_exc()[-2000:])
        return None


def run_sample(method_path, spec, layers, device, tmp: Path, isolate=False) -> dict:
    rec = {"sample_id": spec.sample_id, "seed": spec.seed, "seq_len": spec.seq_len,
           "scenario": spec.scenario, "layers": layers}
    try:
        sample = generate_sample(spec, layers, device)
    except Exception:
        rec.update(status="failure", failure="exception", detail=traceback.format_exc()[-2000:])
        return rec
    evaluate_kv(method_path, sample.kv, sample.queries, sample.info, device, tmp, rec, isolate)
    return rec


def run(method_path, n=10, seed=0, seq_lens=None, scenarios=None, layers=None, device="cpu",
        name=None, results_dir=None, isolate=False):
    specs = build_specs(n, base_seed=seed, seq_lens=seq_lens, scenarios=scenarios)
    cfg = dict(method=str(method_path), n=n, seed=seed, seq_lens=seq_lens, scenarios=scenarios,
               layers=layers, device=device, dataset="synthetic")
    exp = Experiment(name or Path(method_path).stem, cfg, results_dir)
    for spec in specs:
        with tempfile.TemporaryDirectory() as td:
            exp.log(run_sample(method_path, spec, layers, device, Path(td), isolate))
    exp.close()
    return exp.dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=str(ROOT / "compress.py"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-lens", type=int, nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name")
    ap.add_argument("--isolate", action="store_true", help="sandbox compress+decompress (untrusted code)")
    a = ap.parse_args()
    d = run(a.method, a.n, a.seed, a.seq_lens, a.scenarios, a.layers, a.device, a.name, isolate=a.isolate)
    from framework.benchmark.report_generator import report
    print(report(d))

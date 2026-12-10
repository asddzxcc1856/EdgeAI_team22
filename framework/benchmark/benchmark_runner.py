"""Unified benchmark runner (same protocol for every method).

Per sample: generate KV -> compress (in this process) -> torch.save to file (measured bytes)
-> decompress in a SEPARATE python process -> validate -> tensor + attention metrics.

usage: python -m framework.benchmark.benchmark_runner --method compress.py --n 20 --layers 0 17 35
"""
from __future__ import annotations

import argparse
import copy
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
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return "bad_structure", f"layer {i}: not a (k, v) pair"
        for name, a, b in (("key", k, pair[0]), ("value", v, pair[1])):
            if tuple(b.shape) != tuple(a.shape):
                return "shape_mismatch", f"layer {i} {name}: {tuple(a.shape)} vs {tuple(b.shape)}"
            if b.dtype != a.dtype:
                return "dtype_mismatch", f"layer {i} {name}: {a.dtype} vs {b.dtype}"
    return None, ""


def evaluate_kv(method_path, kv, queries, info, device, tmp: Path, rec: dict):
    """Core protocol shared by synthetic and real-model runs.
    Fills `rec`; returns the restored KV (list of (k, v)) or None on failure."""
    timer = StageTimer()
    rec.setdefault("status", "success"); rec.setdefault("failure", None)
    try:
        rec["original_bytes"] = kv_nbytes(kv)
        cls = load_compressor_class(method_path)
        reset_gpu_peak()
        with timer.stage("init"):
            comp = cls(None, None)
        with timer.stage("compress"):
            compressed = comp.compress(copy.deepcopy(kv), queries, info)
        with timer.stage("serialize"):
            data = serialize(compressed)
        rec["serialized_bytes"] = len(data)
        src, dst = tmp / "c.pt", tmp / "d.pt"
        src.write_bytes(data)
        t = time.perf_counter()
        p = subprocess.run([sys.executable, "-m", "framework.benchmark.worker", str(method_path),
                            str(src), str(dst), device], cwd=ROOT, capture_output=True, text=True)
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
        rec["reconstruction"] = kv_reconstruction(kv, out, md)
        rec["attention"] = attention_metrics(queries, kv, out, md)
        rec["compress_s"] = timer.stages["compress"]
        rec["serialize_s"] = timer.stages["serialize"]
        rec["decompress_s"] = w["decompress_s"]
        # end-to-end = init + compress + serialize + (separate-process decompress incl. startup & load)
        rec["end_to_end_s"] = timer.stages["init"] + timer.stages["compress"] + timer.stages["serialize"] + rec["worker_wall_s"]
        rec["gpu_peak_mb"] = gpu_peak_mb(); rec["cpu_peak_mb"] = cpu_peak_rss_mb()
        rec["violations"] = C.sample_violations(rec["original_bytes"], rec["serialized_bytes"], rec["end_to_end_s"])
        return out
    except Exception:
        rec.update(status="failure", failure="exception", detail=traceback.format_exc()[-2000:])
        return None


def run_sample(method_path, spec, layers, device, tmp: Path) -> dict:
    rec = {"sample_id": spec.sample_id, "seed": spec.seed, "seq_len": spec.seq_len,
           "scenario": spec.scenario, "layers": layers}
    try:
        sample = generate_sample(spec, layers, device)
    except Exception:
        rec.update(status="failure", failure="exception", detail=traceback.format_exc()[-2000:])
        return rec
    evaluate_kv(method_path, sample.kv, sample.queries, sample.info, device, tmp, rec)
    return rec


def run(method_path, n=10, seed=0, seq_lens=None, scenarios=None, layers=None, device="cpu",
        name=None, results_dir=None):
    specs = build_specs(n, base_seed=seed, seq_lens=seq_lens, scenarios=scenarios)
    cfg = dict(method=str(method_path), n=n, seed=seed, seq_lens=seq_lens, scenarios=scenarios,
               layers=layers, device=device, dataset="synthetic")
    exp = Experiment(name or Path(method_path).stem, cfg, results_dir)
    for spec in specs:
        with tempfile.TemporaryDirectory() as td:
            exp.log(run_sample(method_path, spec, layers, device, Path(td)))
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
    a = ap.parse_args()
    d = run(a.method, a.n, a.seed, a.seq_lens, a.scenarios, a.layers, a.device, a.name)
    from framework.benchmark.report_generator import report
    print(report(d))

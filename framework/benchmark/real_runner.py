"""Level 3/4 local run on real Qwen3-8B KV: compress -> serialize -> separate-process decompress ->
greedy generation from the RESTORED KV -> compare with the uncompressed baseline.

usage: python -m framework.benchmark.real_runner --method compress.py --split calibration
Performance (local, NOT official) = 100 * sum(compressed scores) / sum(baseline scores).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from framework.benchmark.benchmark_runner import evaluate_kv
from framework.benchmark.experiment_manager import Experiment, ROOT
from framework.data_loader import kv_loader
from framework.evaluation.generation import answer_agreement, logits_divergence, official_performance, score_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=str(ROOT / "compress.py"))
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-gpu-gib", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name")
    a = ap.parse_args()
    files = sorted((ROOT / "datasets" / a.split).glob("*.pt"))[: a.limit]
    model, tok = kv_loader.load_model(max_gpu_gib=a.max_gpu_gib)
    exp = Experiment(a.name or f"real-{Path(a.method).stem}", dict(vars(a), dataset=a.split, level="real-model (local; NOT official)"))
    base_scores, comp_scores = [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        info, item = d["info"], d["item"]
        dev = a.device
        kv = [(k.to(dev), v.to(dev)) for k, v in d["kv"]]
        qs = [q.to(dev) for q in d["queries"]]
        rec = {"sample_id": item["id"], "seed": item["meta"]["seed"], "seq_len": info["seq_len"],
               "scenario": item["category"]}
        with tempfile.TemporaryDirectory() as td:
            out = evaluate_kv(a.method, kv, qs, dict(info, sample_id=item["id"]), dev, Path(td), rec)
        if out is not None:
            g = kv_loader.generate_from_kv(model, tok, d["input_ids"], out, a.max_new_tokens)
            s = score_answer(g["text"], item["answers"])
            rec.update(answer=g["text"], baseline_answer=d["baseline_text"], score=s,
                       baseline_score=d["baseline_score"], agrees_with_baseline=answer_agreement(g["text"], d["baseline_text"]),
                       logits=logits_divergence(d["baseline_first_logits"], g["first_logits"]))
            base_scores.append(d["baseline_score"]); comp_scores.append(s)
        exp.log(rec)
        print(rec["sample_id"], rec["status"], rec.get("failure"), rec.get("score"), flush=True)
        del kv, qs, out
        torch.cuda.empty_cache() if dev.startswith("cuda") else None
    perf = official_performance(comp_scores, base_scores) if base_scores else float("nan")
    (exp.dir / "summary.txt").write_text(f"local_performance (NOT official): {perf}\n")
    exp.close()
    from framework.benchmark.report_generator import report
    print(report(exp.dir)); print("local performance:", perf)


if __name__ == "__main__":
    main()

"""Level 3/4 local run on real Qwen3-8B KV (same protocol for every method):
compress -> serialize (torch.save bytes) -> separate-process decompress -> greedy generation from the
RESTORED KV -> compare with the uncompressed baseline.

usage: python -m framework.benchmark.real_runner --methods registry:kivi_b4 registry:snapkv_r50 --split calibration
       (a method is a compress.py path or `registry:<name>`)
Local Performance (NOT official) = 100 * sum(compressed scores) / sum(baseline scores).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from framework.benchmark.benchmark_runner import evaluate_kv
from framework.benchmark.experiment_manager import Experiment, ROOT
from framework.data_loader import kv_loader
from framework.evaluation.generation import answer_agreement, logits_divergence, score_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=[str(ROOT / "compress.py")])
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-gpu-gib", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = sorted((ROOT / "datasets" / a.split).glob("*.pt"))[: a.limit]
    model, tok = kv_loader.load_model(max_gpu_gib=a.max_gpu_gib)
    exps = {m: Experiment(f"{a.tag}{m.split(':')[-1] if m.startswith('registry:') else Path(m).stem}",
                          dict(vars(a), method=m, dataset=a.split, level="real-model (local; NOT official)"))
            for m in a.methods}
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        info, item = d["info"], d["item"]
        dev = a.device
        kv = [(k.to(dev), v.to(dev)) for k, v in d["kv"]]
        qs = [q.to(dev) for q in d["queries"]]
        for m in a.methods:
            rec = {"sample_id": item["id"], "seed": item["meta"]["seed"], "seq_len": info["seq_len"],
                   "scenario": item["category"]}
            with tempfile.TemporaryDirectory() as td:
                out = evaluate_kv(m, kv, qs, dict(info, sample_id=item["id"]), dev, Path(td), rec)
            if out is not None:
                g = kv_loader.generate_from_kv(model, tok, d["input_ids"], out, a.max_new_tokens)
                rec.update(answer=g["text"], baseline_answer=d["baseline_text"],
                           score=score_answer(g["text"], item["answers"]), baseline_score=d["baseline_score"],
                           agrees_with_baseline=answer_agreement(g["text"], d["baseline_text"]),
                           logits=logits_divergence(d["baseline_first_logits"], g["first_logits"]))
            exps[m].log(rec)
            print(f"{item['id']:28s} {m:28s} {rec['status']:8s} CR={rec.get('original_bytes',0)/max(1,rec.get('serialized_bytes',1)):.2f} "
                  f"score={rec.get('score')}", flush=True)
            del out
        del kv, qs
    for e in exps.values():
        e.close()
    print("\n".join(str(e.dir) for e in exps.values()))


if __name__ == "__main__":
    main()

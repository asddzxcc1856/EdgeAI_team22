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
from framework.data_loader import dataset_adapters, kv_loader
from framework.evaluation.generation import answer_agreement, logits_divergence, score_answer


BASELINE_CACHE = ROOT / "datasets" / "baseline_cache"


def live_sample(model, tok, item, default_new_tokens, cap=None):
    """Prefill on the fly (no KV on disk) + cached uncompressed baseline answer for this item."""
    ids = kv_loader.build_input_ids(tok, item["prompt"])
    d = kv_loader.collect_kv(model, ids, 64)
    mnt = min(item.get("max_new_tokens", default_new_tokens), cap or 10 ** 9)
    cache = BASELINE_CACHE / f"{item['id']}-{mnt}.pt"
    if cache.exists():
        b = torch.load(cache, weights_only=False)
    else:
        g = kv_loader.generate_from_kv(model, tok, ids, d["kv"], mnt)
        b = {"text": g["text"], "first_logits": g["first_logits"]}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(b, cache)
    d.update(item=item, baseline_text=b["text"], baseline_first_logits=b["first_logits"],
             baseline_score=score_answer(b["text"], item["answers"], item.get("match", "all")))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=[str(ROOT / "compress.py")])
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--source", default="files", choices=["files", "ruler", "longbench"],
                    help="files: pre-collected KV in datasets/<split>; ruler/longbench: external dataset, KV built on the fly")
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-gpu-gib", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cap-new-tokens", type=int, default=None, help="upper bound on generated tokens for every item (shared benchmark setting)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--isolate", action="store_true", help="sandbox compress+decompress (untrusted uploads)")
    a = ap.parse_args()
    model, tok = kv_loader.load_model(max_gpu_gib=a.max_gpu_gib)
    if a.source == "files":
        files = sorted((ROOT / "datasets" / a.split).glob("*.pt"))[: a.limit]
        samples = (torch.load(f, map_location="cpu", weights_only=False) for f in files)
    else:
        kw = dict(per_task=a.per_task, seed=a.seed, tasks=a.tasks, tok=tok)
        items = (dataset_adapters.ruler_items(lengths=a.lengths, **kw) if a.source == "ruler"
                 else dataset_adapters.longbench_items(**kw))[: a.limit]
        samples = (live_sample(model, tok, it, min(a.max_new_tokens, a.cap_new_tokens or 10 ** 9), a.cap_new_tokens) for it in items)
    exps = {m: Experiment(f"{a.tag}{m.split(':')[-1] if m.startswith('registry:') else Path(m).stem}",
                          dict(vars(a), method=m, dataset=a.source if a.source != "files" else a.split,
                               level="real-model (local; NOT official)"))
            for m in a.methods}
    for d in samples:
        info, item = d["info"], d["item"]
        mnt = min(item.get("max_new_tokens", a.max_new_tokens), a.cap_new_tokens or 10 ** 9)
        match = item.get("match", "all")
        dev = a.device
        kv = [(k.to(dev), v.to(dev)) for k, v in d["kv"]]
        qs = [q.to(dev) for q in d["queries"]]
        for m in a.methods:
            rec = {"sample_id": item["id"], "seed": item["meta"]["seed"], "seq_len": info["seq_len"],
                   "scenario": item["category"], "match": match}
            with tempfile.TemporaryDirectory() as td:
                out = evaluate_kv(m, kv, qs, dict(info, sample_id=item["id"]), dev, Path(td), rec, a.isolate, ctor=(model, tok),
                                  observe=lambda comp, ids=d["input_ids"]: kv_loader.run_observed_prefill(model, ids, comp))
            if out is not None:
                g = kv_loader.generate_from_compressed(model, tok, d["input_ids"], out, mnt)
                rec.update(answer=g["text"], baseline_answer=d["baseline_text"],
                           score=score_answer(g["text"], item["answers"], match), baseline_score=d["baseline_score"],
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

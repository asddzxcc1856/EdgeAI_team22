"""Collect real Qwen3-8B KV + uncompressed baseline answers.

usage: python -m framework.data_loader.collect_real --split calibration --lengths 4096 --seed 1
Each sample -> datasets/<split>/<id>.pt (kv, queries, input_ids, prompt meta, baseline answer/logits).
Splits (development/calibration/validation/test) must use different seeds; never tune on `test`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from framework.benchmark.experiment_manager import ROOT
from framework.data_loader import kv_loader, prompt_loader
from framework.evaluation.generation import score_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["calibration", "validation", "test", "synthetic"])
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gpu-gib", type=float, default=None)
    ap.add_argument("--query-len", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    a = ap.parse_args()
    model, tok = kv_loader.load_model(max_gpu_gib=a.max_gpu_gib)
    out_dir = ROOT / "datasets" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in prompt_loader.build_suite(tok, a.lengths, a.depths, a.seed):
        path = out_dir / f"{item['id']}.pt"
        if path.exists():
            print("skip existing", path.name); continue          # never overwrite
        ids = kv_loader.build_input_ids(tok, item["prompt"])
        d = kv_loader.collect_kv(model, ids, a.query_len)
        base = kv_loader.generate_from_kv(model, tok, ids, d["kv"], a.max_new_tokens)
        d.update(item=item, baseline_text=base["text"], baseline_token_ids=base["token_ids"],
                 baseline_first_logits=base["first_logits"],
                 baseline_score=score_answer(base["text"], item["answers"]),
                 model=kv_loader.MODEL_ID, torch=torch.__version__)
        torch.save(d, path)
        print(f"{item['id']}: T={d['info']['seq_len']} base={base['text']!r} score={d['baseline_score']}", flush=True)


if __name__ == "__main__":
    main()

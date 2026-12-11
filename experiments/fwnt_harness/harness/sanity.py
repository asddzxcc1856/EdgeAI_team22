"""Sanity checks against Hugging Face generate() and timing of the building blocks.

  .venv/bin/python -m harness.sanity --model Qwen/Qwen3-4B [--gpu-mem 9]
"""

import argparse
import time

import torch

from harness.common import Decoder, build_input_ids, eos_ids, load_model, load_submission, prefill, read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--data", default="data/dev.jsonl")
    args = p.parse_args()
    model, tok = load_model(args.model, args.gpu_mem)
    eos = eos_ids(model, tok)
    comp = load_submission("compress.py").KVCompressor(model, tok)
    dec = Decoder(model)
    prompts = ["What is the capital of France? Answer in one word.",
               "List three prime numbers greater than 10, separated by commas."]
    for pr in prompts:
        ids = build_input_ids(tok, pr)
        with torch.no_grad():
            ref = model.generate(ids.to("cuda"), max_new_tokens=24, do_sample=False)[0, ids.shape[1]:].tolist()
        kv, q, first, _ = prefill(model, ids, comp)
        S = ids.shape[1]
        mine = dec.run([(k, v) for k, v in kv], ids, S, "C", first, 24, eos)
        mine_eager = Decoder(model, "eager").run([(k, v) for k, v in kv], ids, S, "C", first, 24, eos)
        ref = ref[: len(mine)]
        print("HF  :", repr(tok.decode(ref)))
        print("ours:", repr(tok.decode(mine)), "match" if ref == mine else "MISMATCH",
              "| eager", "match" if mine_eager == mine else "MISMATCH")
        # compressor-internal forward (teacher forcing) must agree with the decoder
        comp.max_new = 24
        full = [(k, v, None) for k, v in kv]
        g = comp._greedy(full, first, S, [], 23)
        print("comp:", "match" if [first] + g == mine else f"MISMATCH {tok.decode([first] + g)!r}")
        g2 = comp._greedy(full, first, S, g, 23)  # teacher-forced path (q_len > 1)
        marg = comp._check(full, {"inp0": first, "pos0": S, "targets": g})
        print("teacher-forced:", "match" if g2 == g else "MISMATCH", "min margin", round(float(marg.min()), 3))
        print("q shape", tuple(q[0].shape), "kv shape", tuple(kv[0][0].shape))
    # timing on the longest dev prompt
    try:
        data = read_jsonl(args.data)
        ex = max(data, key=lambda r: r["n_tokens"])
        ids = build_input_ids(tok, ex["prompt"])
        torch.cuda.reset_peak_memory_stats()
        kv, q, first, t_pre = prefill(model, ids, comp)
        S = ids.shape[1]
        t0 = time.time()
        out = dec.run([(k, v) for k, v in kv], ids, S, "C", first, 32, eos)
        torch.cuda.synchronize()
        t_dec = time.time() - t0
        print(f"S={S} prefill {t_pre:.2f}s, decode {len(out)} tokens {t_dec:.2f}s "
              f"({t_dec / max(len(out) - 1, 1) * 1000:.0f} ms/token), peak mem "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, answer {tok.decode(out)!r}")
    except FileNotFoundError:
        print("no dev data yet; skipped timing")


if __name__ == "__main__":
    main()

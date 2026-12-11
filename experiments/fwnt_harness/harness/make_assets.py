"""Build assets.pt: per-(layer, KV head) means of pre-RoPE keys and of values over generic calibration
prompts. compress.py subtracts them before quantization (they carry most of the key energy).

  .venv/bin/python -m harness.make_assets --model Qwen/Qwen3-8B --data data/calib/dev.jsonl \
      --exclude data/dev.jsonl data/heldout.jsonl --n 32 --out assets.pt
"""

import argparse

import torch

from harness.common import build_input_ids, load_model, prefill, read_jsonl


class _NoComp:
    query_window = 1


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", default="data/calib/dev.jsonl")
    p.add_argument("--exclude", nargs="*", default=["data/dev.jsonl", "data/heldout.jsonl"])
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--out", default="assets.pt")
    args = p.parse_args()
    seen = {r["prompt"] for f in args.exclude for r in read_jsonl(f)}
    rows = [r for r in read_jsonl(args.data) if r["prompt"] not in seen][: args.n]
    model, tok = load_model(args.model, args.gpu_mem)
    m = model.model
    cfg = model.config
    L, H, D = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
    sk = torch.zeros(L, H, D, dtype=torch.float64, device="cuda")
    sv = torch.zeros_like(sk)
    for i, r in enumerate(rows):
        ids = build_input_ids(tok, r["prompt"])
        S = ids.shape[1]
        kv, _, _, _ = prefill(model, ids, _NoComp())
        cos, sin = m.rotary_emb(kv[0][0], torch.arange(S, device=kv[0][0].device).view(1, -1))
        c, s = cos[0].float().cuda(), sin[0].float().cuda()
        for l in range(L):
            k = kv[l][0][0].float().cuda()[:, 1:]  # skip the attention-sink token
            v = kv[l][1][0].float().cuda()[:, 1:]
            kpre = k * c[1:] - rot_half(k) * s[1:]
            sk[l] += kpre.mean(1).double() / len(rows)  # every prompt weighs the same
            sv[l] += v.mean(1).double() / len(rows)
        print(f"[{i + 1}/{len(rows)}] {r['task']} S={S}", flush=True)
        del kv
        torch.cuda.empty_cache()
    torch.save({"model": args.model, "hidden_size": int(cfg.hidden_size), "n_prompts": len(rows),
                "mu_k": sk.half().cpu(), "mu_v": sv.half().cpu()}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

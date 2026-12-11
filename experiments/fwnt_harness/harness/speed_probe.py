"""Time the two operations that dominate compress(): single-token decode steps and a batched
teacher-forced pass, on a ~4k-token cache. Used to scale KVC_TIME when the local machine is slower
than the official one (e.g. Qwen3-8B with CPU offload vs RTX 5090).

  python -m harness.speed_probe --model Qwen/Qwen3-4B
  python -m harness.speed_probe --model Qwen/Qwen3-8B --gpu-mem 9
"""

import argparse
import json
import time

import torch

from harness.common import Decoder, load_model


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--gpu-mem", type=float, default=0)
    p.add_argument("--S", type=int, default=4000)
    p.add_argument("--steps", type=int, default=12)
    a = p.parse_args()
    model, tok = load_model(a.model, a.gpu_mem or None)
    cfg = model.config
    torch.manual_seed(0)
    ids = torch.randint(1000, 20000, (1, a.S), device="cuda")
    out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    kv = [(l.keys, l.values) for l in pkv.layers] if hasattr(pkv, "layers") else list(pkv)
    del out
    dec = Decoder(model)
    cache = [[k.clone(), v.clone(), None] for k, v in kv]
    dec._step(cache, 100, a.S, "cuda")  # warm-up
    torch.cuda.synchronize()
    t = time.time()
    for i in range(a.steps):
        dec._step(cache, 100 + i, a.S + 1 + i, "cuda")
    torch.cuda.synchronize()
    step = (time.time() - t) / a.steps
    torch.cuda.synchronize()
    t = time.time()
    model(input_ids=ids[:, :32], use_cache=False)
    torch.cuda.synchronize()
    batch32 = time.time() - t
    print(json.dumps({"model": a.model, "gpu_mem": a.gpu_mem, "decode_step_s": step, "forward32_s": batch32,
                      "layers": cfg.num_hidden_layers}))


if __name__ == "__main__":
    main()

"""Add V component weights to kvtc2/assets.pt: wv[l][j] = sum_h u_j[h]^T (sum_{q in group h} W_o,q^T W_o,q) u_j[h],
the output-space energy of a unit error along V PCA component j (W_o read from the Qwen3-8B checkpoint).
Weights are normalized to mean 1 per layer. Only fixed model-derived parameters (no test data).

  .venv/bin/python harness/make_kvtc2_wv.py --assets kvtc2/assets.pt --model Qwen/Qwen3-8B
"""
import argparse
import glob
import os

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="kvtc2/assets.pt")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    a = p.parse_args()
    A = torch.load(a.assets, map_location="cpu")
    files = sorted(glob.glob(os.path.join(snapshot_download(a.model, local_files_only=True), "*.safetensors")))
    where = {}
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for k in sf.keys():
                if k.endswith("self_attn.o_proj.weight"):
                    where[k] = f
    Hq, Hkv, D = 32, 8, 128
    G = Hq // Hkv
    wv = []
    for l in range(len(A["V_v"])):
        name = f"model.layers.{l}.self_attn.o_proj.weight"
        with safe_open(where[name], framework="pt") as sf:
            W = sf.get_tensor(name).double()          # [4096, Hq*D]
        U = A["V_v"][l].double()                     # [Hkv*D, r]
        w = torch.zeros(U.shape[1], dtype=torch.float64, device="cpu")
        for h in range(Hkv):
            Wh = W[:, h * G * D:(h + 1) * G * D].view(-1, G, D)  # [4096, G, D]
            M = torch.einsum("ogd,oge->de", Wh, Wh)               # [D, D]
            Uh = U[h * D:(h + 1) * D]                             # [D, r]
            w += ((Uh.T @ M) * Uh.T).sum(1)
        w = w / w.mean()
        wv.append(w.float().cpu())
        if l % 6 == 0:
            print(l, "wv min/median/max", round(float(w.min()), 3), round(float(w.median()), 3), round(float(w.max()), 3),
                  "first8", [round(float(x), 2) for x in w[:8]])
    A["wv"] = wv
    torch.save(A, a.assets)
    print("saved", a.assets)


if __name__ == "__main__":
    main()

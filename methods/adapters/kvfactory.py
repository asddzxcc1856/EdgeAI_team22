"""Adapter: OFFICIAL SnapKV / PyramidKV (KVCache-Factory, Zefan-Cai/KVCache-Factory) -> competition interface.

Upstream code is imported unmodified from methods/upstream/kvcache-factory (pinned commit in
methods/upstream/pins.tsv). Differences from the original setting (classification: *Adapted implementation*):
  * Upstream runs inside the model's prefill and sees queries for ALL tokens; the interface gives only the last
    `Tq` (=64) queries, so the query tensor is zero-padded in front. Upstream only reads the last `window_size`
    queries, with window_size := Tq, so scores are unchanged.
  * Upstream returns the kept K/V but NOT their positions; positions are recovered by exact bitwise row matching
    (int16 view of bf16 rows hashed with a fixed random int64 vector) so decompress can restore the full
    [1,H,T,D] shape (evicted slots zero-filled, as in methods/lib/evict.py).
  * Optional KIVI-style quantisation of the kept tokens (hybrid) via methods/lib/kvcodec.py (own code).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from methods.lib import evict, kvcodec

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "methods" / "upstream" / "kvcache-factory" / "pyramidkv" / "pyramidkv_utils.py"
_mod = None


def upstream():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("kvfactory_utils", UPSTREAM)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


def _row_hash(x: torch.Tensor) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(12345)
    r = torch.randint(-2 ** 62, 2 ** 62, (x.shape[-1],), generator=g, dtype=torch.int64).to(x.device)
    return (x.view(torch.int16).to(torch.int64) * r).sum(-1)


def recover_indices(k_full, v_full, k_kept, v_kept) -> torch.Tensor:
    """[H, m] positions of kept rows inside the full sequence (exact bitwise match of K and V rows)."""
    H = k_full.shape[1]
    h_full = _row_hash(k_full[0]) + 3 * _row_hash(v_full[0])          # [H, T]
    h_kept = _row_hash(k_kept[0]) + 3 * _row_hash(v_kept[0])          # [H, m]
    sorted_h, perm = h_full.sort(dim=-1)
    pos = torch.searchsorted(sorted_h, h_kept)
    pos = pos.clamp_max(sorted_h.shape[-1] - 1)
    idx = torch.gather(perm, 1, pos)
    ok = torch.gather(h_full, 1, idx) == h_kept
    if not bool(ok.all()):
        raise RuntimeError("could not map kept rows back to positions (duplicate or modified rows)")
    return idx


def make_compressor(method: str, ratio: float, k_bits: int = 16, v_bits: int = 16, group: int = 32, residual: int = 64,
                    kernel_size: int = 7, beta: int = 20):
    assert method in ("snapkv", "pyramidkv")

    class KVCompressor:
        config = dict(method=f"official_{method}", ratio=ratio, k_bits=k_bits, v_bits=v_bits)

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            U = upstream()
            L, layers = len(kv), []
            for l, (k, v) in enumerate(kv):
                T, Tq = k.shape[2], queries[l].shape[2]
                cap = max(Tq + 1, int(round(ratio * T)))
                qfull = torch.zeros(1, queries[l].shape[1], T, k.shape[-1], dtype=k.dtype, device=k.device)
                qfull[:, :, -Tq:] = queries[l].to(k.device, k.dtype)
                if method == "snapkv":
                    cl = U.SnapKVCluster(window_size=Tq, max_capacity_prompt=cap, kernel_size=kernel_size, pooling="avgpool")
                else:
                    cl = U.PyramidKVCluster(num_hidden_layers=L, window_size=Tq, max_capacity_prompt=cap,
                                            kernel_size=kernel_size, pooling="avgpool", beta=beta, layer_idx=l)
                k2, v2 = cl.update_kv(k, qfull, v, None, queries[l].shape[1] // k.shape[1])
                del qfull
                idx = recover_indices(k, v, k2, v2)
                order = idx.sort(dim=-1)
                idx, k2, v2 = order.values, evict.gather(k2, order.indices), evict.gather(v2, order.indices)
                layers.append({"T": T, "idx": idx.to(torch.int16),
                               "k": kvcodec.encode(k2, "key", k_bits, group, residual),
                               "v": kvcodec.encode(v2, "value", v_bits, group, residual)})
            return {"layers": layers}

        def decompress(self, c):
            out = []
            for e in c["layers"]:
                k, v = kvcodec.decode(e["k"]), kvcodec.decode(e["v"])
                idx = e["idx"].long()
                out.append((evict.scatter_zero(k, idx, e["T"]), evict.scatter_zero(v, idx, e["T"])))
            return out

    return KVCompressor

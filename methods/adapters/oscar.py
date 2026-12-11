"""Adapter: OScaR (Su et al., arXiv 2605.19660, official repo ZunhaiSu/OScaR-KV-Quant) -> competition interface.

Classification: *Adapted implementation*.
  * The upstream building blocks are imported UNMODIFIED from methods/upstream/oscar-official
    (`hadamard_rotation`, `_norm_factor_extract`): head-dim Hadamard rotation of K and V, blockwise token-dimension
    Hadamard rotation of K (`k_token_rotation`), per-token norm factoring of K (`norm_rsqrt`, Omni-Token Scaling).
  * Upstream only *fake-quantises* inside Qwen3 attention (and has CUDA kernels for packing); here the same
    transformed tensors are really packed with methods/lib/quant.py (asymmetric min-max, fp16 scale+zero; upstream
    uses an integer zero-point -> tiny numerical difference) so serialized bytes are real.
  * Upstream residual buffer (KIVI style): tokens beyond the last full `res`-block stay full precision (bf16).
  * Decompress inverts every transform (Hadamard is self-inverse) and returns K/V in the ORIGINAL basis.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from methods.lib import entropy, quant

_UP = Path(__file__).resolve().parents[1] / "upstream" / "oscar-official" / "kv_cache_compression" / "quarot_utils.py"
_mod = None


def _U():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("oscar_quarot_utils", _UP)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


def _tok_rot(x, res):            # x [1,H,T,D], T % res == 0 : Hadamard along tokens inside each res-block
    B, H, T, D = x.shape
    y = x.reshape(B, H, T // res, res, D).transpose(3, 4)
    y = _U().hadamard_rotation(y)
    return y.transpose(3, 4).reshape(B, H, T, D)


def make_compressor(k_bits=2, v_bits=2, group=32, res=128, token_rot=True, norm="norm_rsqrt", zl=0, hadamard=True):
    U = _U()
    rot = (lambda t: U.hadamard_rotation(t)) if hadamard else (lambda t: t.float())

    class KVCompressor:
        query_window = 64

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            layers = []
            for k, v in kv:
                T = k.shape[2]
                Tq = (T // res) * res
                e = {"T": T, "Tq": Tq}
                if Tq == 0:
                    e["k_raw"], e["v_raw"] = k.clone(), v.clone()
                    layers.append(e)
                    continue
                kq = rot(k[:, :, :Tq].float())
                if token_rot:
                    kq = _tok_rot(kq, res)
                if norm:
                    kq, nrm = U._norm_factor_extract(kq, norm)
                    e["norm"] = nrm.to(torch.float16)
                B, H, _, D = kq.shape
                kt = kq.permute(0, 1, 3, 2).reshape(B, H, D, Tq // group, group)   # per-channel groups along tokens
                p, s, z = quant.quantize(kt.float(), k_bits, dim=-1)
                e["k"] = {"p": p, "s": s, "z": z, "bits": k_bits, "shape": tuple(kt.shape)}
                vq = rot(v[:, :, :Tq].float())
                vt = vq.reshape(B, H, Tq, D // group, group)                         # per-token groups along head dim
                p, s, z = quant.quantize(vt.float(), v_bits, dim=-1)
                e["v"] = {"p": p, "s": s, "z": z, "bits": v_bits, "shape": tuple(vt.shape)}
                e["k_res"], e["v_res"] = k[:, :, Tq:].clone(), v[:, :, Tq:].clone()   # clone: a view would drag the whole storage into torch.save
                layers.append(e)
            out = {"layers": layers}
            return entropy.wrap(out, zl) if zl else out

        def decompress(self, c):
            c = entropy.unwrap(c) if zl else c
            out = []
            for e in c["layers"]:
                if "k_raw" in e:
                    out.append((e["k_raw"], e["v_raw"]))
                    continue
                d = e["k"]
                kt = quant.dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])
                B, H, D, ng, g = kt.shape
                kq = kt.reshape(B, H, D, ng * g).permute(0, 1, 3, 2)
                if norm:
                    kq = kq * e["norm"].float()
                if token_rot:
                    kq = _tok_rot(kq, res)
                k = rot(kq)
                d = e["v"]
                vt = quant.dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])
                v = rot(vt.reshape(B, H, e["Tq"], D))
                out.append((torch.cat([k.to(torch.bfloat16), e["k_res"]], 2), torch.cat([v.to(torch.bfloat16), e["v_res"]], 2)))
            return out

    return KVCompressor

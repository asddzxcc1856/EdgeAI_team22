"""Auto-generated from methods/registry.py::starkv_e99_q8_z. Do not edit; rebuild with build_submission.py."""
import math
import zlib

import torch
import torch.nn.functional as F




F16_MAX = 65000.0


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 codes (any shape) -> flat packed uint8 (8//bits codes per byte)."""
    flat = codes.reshape(-1)
    if bits == 8:
        return flat.contiguous()
    per = 8 // bits
    pad = (-flat.numel()) % per
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    sh = torch.arange(per, device=flat.device, dtype=torch.uint8) * bits
    return (flat.view(-1, per) << sh).sum(1, dtype=torch.int32).to(torch.uint8)


def unpack(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    if bits == 8:
        return packed[:numel]
    per = 8 // bits
    sh = torch.arange(per, device=packed.device, dtype=torch.uint8) * bits
    mask = (1 << bits) - 1
    return ((packed.unsqueeze(1) >> sh) & mask).reshape(-1)[:numel]


def quantize(x: torch.Tensor, bits: int, dim: int):
    """x float32; groups = slices along `dim`. -> (packed, scale16, zero16)."""
    lo = x.amin(dim=dim, keepdim=True).clamp(-F16_MAX, F16_MAX)
    hi = x.amax(dim=dim, keepdim=True).clamp(-F16_MAX, F16_MAX)
    levels = (1 << bits) - 1
    scale = ((hi - lo) / levels).clamp_min(1e-8).half()
    zero = lo.half()
    codes = ((x - zero.float()) / scale.float()).round().clamp_(0, levels).to(torch.uint8)
    return pack(codes, bits), scale, zero


def dequantize(packed, scale, zero, bits: int, shape) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    codes = unpack(packed, bits, n).view(shape).float()
    return codes * scale.float() + zero.float()


import zlib


MIN_BYTES = 4096


def wrap(obj, level: int = 3):
    if isinstance(obj, torch.Tensor):
        if obj.dtype == torch.uint8 and obj.numel() >= MIN_BYTES:
            raw = obj.detach().cpu().contiguous().numpy().tobytes()
            z = zlib.compress(raw, level)
            if len(z) < len(raw):
                return {"__z": torch.frombuffer(bytearray(z), dtype=torch.uint8).clone().to(obj.device),
                        "n": obj.numel(), "shape": tuple(obj.shape)}
        return obj
    if isinstance(obj, dict):
        return {k: wrap(v, level) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(wrap(v, level) for v in obj)
    return obj


def unwrap(obj):
    if isinstance(obj, dict):
        if "__z" in obj:
            dev = obj["__z"].device                      # wherever the loader placed the payload
            raw = zlib.decompress(obj["__z"].cpu().numpy().tobytes())
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().view(obj["shape"]).to(dev)
        return {k: unwrap(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(unwrap(v) for v in obj)
    return obj





def _enc_mat(x: torch.Tensor, bits: int):
    if bits >= 16:
        return {"w": x.to(torch.float16)}
    p, s, z = quantize(x.float(), bits, dim=1)
    return {"p": p, "s": s, "z": z, "shape": tuple(x.shape), "bits": bits}


def _dec_mat(d) -> torch.Tensor:
    if "w" in d:
        return d["w"].float()
    return dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])


def _factor(x: torch.Tensor, rank: int, niter: int, energy: float = 0.0):
    """energy > 0 (STAR-KV-style adaptive rank, here by a spectral-energy threshold instead of the paper's learned soft
    threshold): keep the smallest r <= rank whose cumulative sigma^2 reaches `energy` of the captured spectrum."""
    r = min(rank, min(x.shape))
    u, s, v = torch.svd_lowrank(x, q=min(r + 8, min(x.shape)), niter=niter)
    if energy > 0:
        e = (s[:r] ** 2).cumsum(0) / (s[:r] ** 2).sum()
        r = int((e < energy).sum().item()) + 1
    u, s, v = u[:, :r], s[:r], v[:, :r]
    rs = s.sqrt()
    return u * rs, (v * rs).t()                  # [T, r], [r, C]


def make_compressor(cfg: dict):
    G = cfg.get("group_layers", 4)
    rk, rv = cfg.get("rank_k", 384), cfg.get("rank_v", 576)
    lb = cfg.get("lat_bits", 16)
    niter = cfg.get("niter", 2)
    zl = cfg.get("zlib", 0)
    en = cfg.get("energy", 0.0)

    class KVCompressor:
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            L, groups = len(kv), []
            for s in range(0, L, G):
                lay = kv[s:s + G]
                H, T, D = lay[0][0].shape[1], lay[0][0].shape[2], lay[0][0].shape[3]
                ent = {"n": len(lay), "H": H, "T": T, "D": D}
                for name, i, r in (("k", 0, rk), ("v", 1, rv)):
                    x = torch.cat([l[i][0] for l in lay], dim=0)                       # [n*H, T, D]
                    x = x.transpose(0, 1).reshape(T, -1).float()                    # [T, n*H*D]
                    a, b = _factor(x, r, niter, en)
                    ent[name] = (_enc_mat(a, lb), _enc_mat(b, lb))
                groups.append(ent)
            res = {"groups": groups}
            return wrap(res, zl) if zl else res

        def decompress(self, c):
            c = unwrap(c) if zl else c
            out = []
            for e in c["groups"]:
                n, H, T, D = e["n"], e["H"], e["T"], e["D"]
                rec = []
                for name in ("k", "v"):
                    a, b = e[name]
                    x = (_dec_mat(a) @ _dec_mat(b)).view(T, n * H, D).transpose(0, 1)   # [n*H, T, D]
                    rec.append(x.view(n, H, T, D).unsqueeze(1).to(torch.bfloat16))      # [n,1,H,T,D]
                for i in range(n):
                    out.append((rec[0][i], rec[1][i]))
            return out

    return KVCompressor



_Impl = make_compressor({'energy': 0.99,
 'group_layers': 4,
 'lat_bits': 8,
 'rank_k': 640,
 'rank_v': 768,
 'zlib': 3})


class KVCompressor:
    query_window = 64

    def __init__(self, model=None, tokenizer=None):
        self._impl = _Impl(model, tokenizer)

    def compress(self, kv, queries, info):
        return self._impl.compress(kv, queries, info)

    def decompress(self, compressed):
        return self._impl.decompress(compressed)

"""Auto-generated from methods/registry.py::snapkv_r60_kivi2. Do not edit; rebuild with build_submission.py."""
import math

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





def _lowrank(res2d: torch.Tensor, r: int):
    torch.manual_seed(0)
    U, S, V = torch.svd_lowrank(res2d, q=r, niter=2)
    return (U * S).half(), V.t().contiguous().half()


def kv_encode(x: torch.Tensor, kind: str, bits: int, G: int = 32, R: int = 0, rank: int = 0,
           key_mode: str = "channel") -> dict:
    if bits >= 16:
        return {"raw": x}
    B, H, T, D = x.shape
    n_q = max(0, ((T - R) // G) * G)
    out = {"bits": bits, "kind": kind, "G": G, "dtype": str(x.dtype).split(".")[-1], "n_q": n_q,
           "res": x[:, :, n_q:].clone()}
    if n_q == 0:
        return out
    xq = x[:, :, :n_q].float()
    if kind == "key" and key_mode == "channel":
        xr = xq.view(B, H, n_q // G, G, D)
        p, s, z = quantize(xr, bits, dim=3)
        shape = xr.shape
    else:                                   # value (and ablation key): groups along channels
        g = min(G, D)
        xr = xq.view(B, H, n_q, D // g, g)
        p, s, z = quantize(xr, bits, dim=4)
        shape = xr.shape
    out.update(p=p, s=s, z=z, shape=tuple(shape), mode=("channel" if kind == "key" and key_mode == "channel" else "token"))
    if rank > 0:
        deq = dequantize(p, s, z, bits, shape).view(B, H, n_q, D)
        res = (xq - deq).permute(0, 2, 1, 3).reshape(n_q, H * D)
        out["A"], out["Bm"] = _lowrank(res, min(rank, n_q, H * D))
    return out


def kv_decode(d: dict) -> torch.Tensor:
    if "raw" in d:
        return d["raw"]
    dt = getattr(torch, d["dtype"])
    if d["n_q"] == 0:
        return d["res"]
    x = dequantize(d["p"], d["s"], d["z"], d["bits"], d["shape"])
    B, H = d["shape"][0], d["shape"][1]
    D = d["res"].shape[-1]
    x = x.reshape(B, H, d["n_q"], D)
    if "A" in d:
        low = (d["A"].float() @ d["Bm"].float()).view(d["n_q"], H, D).permute(1, 0, 2).unsqueeze(0)
        x = x + low
    return torch.cat([x.to(dt), d["res"]], dim=2)





def streaming_indices(T: int, keep: int, sink: int = 4) -> torch.Tensor:
    keep = min(keep, T)
    sink = min(sink, keep)
    return torch.cat([torch.arange(sink), torch.arange(T - (keep - sink), T)])


def snapkv_indices(q, k, keep: int, pool: int = 7, sink: int = 4) -> torch.Tensor:
    """q [1,Hq,Tq,D] window queries (the last Tq positions), k [1,Hkv,T,D] -> idx [Hkv, keep] sorted.
    score_j = sum over window queries & grouped q-heads of causal softmax attention to key j,
    avg-pooled (kernel `pool`) over neighbouring tokens; window tokens are always kept."""
    Hkv, T = k.shape[1], k.shape[2]
    Hq, Tq = q.shape[1], q.shape[2]
    keep = min(keep, T)
    Tq = min(Tq, T, keep)
    q = q[:, :, -Tq:].float()
    g = Hq // Hkv
    kk = k.float().repeat_interleave(g, dim=1)
    logits = q @ kk.transpose(-1, -2) / math.sqrt(q.shape[-1])            # [1,Hq,Tq,T]
    dev = q.device
    pos_q = torch.arange(T - Tq, T, device=dev).view(Tq, 1)
    mask = torch.arange(T, device=dev).view(1, T) > pos_q
    p = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    score = p.sum(dim=2).view(1, Hkv, g, T).sum(dim=2)[0]                  # [Hkv, T]
    if pool > 1:
        score = F.avg_pool1d(score.unsqueeze(0), pool, stride=1, padding=pool // 2).squeeze(0)[:, :T]
    score[:, T - Tq:] = float("inf")                                        # keep observation window
    score[:, :min(sink, T)] = float("inf")                                  # keep sink tokens
    idx = score.topk(keep, dim=-1).indices.sort(dim=-1).values
    return idx


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [1,H,T,D], idx [H,k] -> [1,H,k,D]"""
    return torch.gather(x, 2, idx.view(1, *idx.shape, 1).expand(1, -1, -1, x.shape[-1]))


def scatter_zero(xk: torch.Tensor, idx: torch.Tensor, T: int) -> torch.Tensor:
    out = xk.new_zeros(1, xk.shape[1], T, xk.shape[-1])
    out.scatter_(2, idx.view(1, *idx.shape, 1).expand(1, -1, -1, xk.shape[-1]), xk)
    return out





def make_compressor(cfg: dict):
    sel = cfg.get("select")              # None | "streaming" | "snapkv"
    ratio = cfg.get("ratio", 1.0)        # fraction of tokens kept by selection
    pyramid = cfg.get("pyramid", 0.0)    # layer-budget slope alpha (PyramidKV-style), 0 = uniform
    kb, vb = cfg.get("k_bits", 16), cfg.get("v_bits", 16)
    G, R = cfg.get("group", 32), cfg.get("residual", 0)
    rank, key_mode = cfg.get("rank", 0), cfg.get("key_mode", "channel")

    class KVCompressor:
        config = dict(cfg)

        def __init__(self, model=None, tokenizer=None):
            pass

        def _layer_ratio(self, l, L):
            if not pyramid or L == 1:
                return ratio
            return min(1.0, max(0.02, ratio * (1 + pyramid * (1 - 2 * l / (L - 1)))))

        def compress(self, kv, queries, info):
            L, layers = len(kv), []
            for l, (k, v) in enumerate(kv):
                T = k.shape[2]
                entry = {"T": T}
                if sel:
                    keep = max(1, int(round(T * self._layer_ratio(l, L))))
                    if sel == "streaming":
                        base = streaming_indices(T, keep)
                        idx = base.unsqueeze(0).expand(k.shape[1], -1).to(k.device)
                        entry["span"] = (int(base[0]), keep)     # contiguous parts; idx rebuilt on decode
                    else:
                        idx = snapkv_indices(queries[l], k, keep).to(k.device)
                        entry["idx"] = idx.to(torch.int16)
                    k, v = gather(k, idx), gather(v, idx)
                entry["k"] = kv_encode(k, "key", kb, G, R, rank, key_mode)
                entry["v"] = kv_encode(v, "value", vb, G, R, rank)
                layers.append(entry)
            return {"cfg": 1, "layers": layers, "H": kv[0][0].shape[1]}

        def decompress(self, c):
            out = []
            for e in c["layers"]:
                k, v = kv_decode(e["k"]), kv_decode(e["v"])
                T = e["T"]
                if sel:
                    if "idx" in e:
                        idx = e["idx"].long()
                    else:
                        idx = streaming_indices(T, e["span"][1]).unsqueeze(0).expand(c["H"], -1).to(k.device)
                    k, v = scatter_zero(k, idx, T), scatter_zero(v, idx, T)
                out.append((k, v))
            return out

    return KVCompressor



_Impl = make_compressor({'group': 32,
 'k_bits': 2,
 'ratio': 0.6,
 'residual': 64,
 'select': 'snapkv',
 'v_bits': 2})


class KVCompressor:
    query_window = 64

    def __init__(self, model=None, tokenizer=None):
        self._impl = _Impl(model, tokenizer)

    def compress(self, kv, queries, info):
        return self._impl.compress(kv, queries, info)

    def decompress(self, compressed):
        return self._impl.decompress(compressed)

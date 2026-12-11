"""PuzzleKV-style page-wise low-rank KV compression (arXiv 2608.23843; re-implemented from the paper text).
Per layer and KV head the token axis is cut into pages of P tokens. The first `sink` tokens and the last `window` tokens (and any
ragged tail) stay dense (bf16). Every other page X_p [P,d] is replaced by truncated-SVD factors  X_p ~= L_p R_p  with
L_p = U_r  [P,r],  R_p = Sigma_r W_r^T [r,d]  (rank r_K for keys, r_V for values), computed batched via the eigenvectors of the
P x P Gram matrix X X^T. Optional symmetric per-row int4/int8 quantisation of the factors (paper: 'complementary to quantisation')
and zlib. Storage fraction per page pair = (rK+rV)(P+d)/(2Pd) (paper eq. 3) before quantisation.
Not done vs. the paper: mixed-attention kernel (we decompress to dense), pre-RoPE keys (paper Table 14: slightly better)."""
import torch

from . import entropy


def _qrow(x, bits):
    qmax = 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (x / s).round().clamp(-qmax, qmax).to(torch.int8), s.half()


def _pack4(q):
    u = (q + 8).to(torch.uint8)
    if u.shape[-1] % 2:
        u = torch.nn.functional.pad(u, (0, 1), value=8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _unpack4(p, n):
    lo, hi = (p & 15).to(torch.int8) - 8, (p >> 4).to(torch.int8) - 8
    return torch.stack([lo, hi], dim=-1).flatten(-2)[..., :n]


def _factor(x, r):
    """x [N,P,d] float -> L [N,P,r], R [N,r,d] (batched truncated SVD via Gram eigenvectors)."""
    G = x @ x.transpose(-1, -2)
    _, Q = torch.linalg.eigh(G)
    L = Q[..., -r:].flip(-1)
    return L, L.transpose(-1, -2) @ x


def make_compressor(cfg):
    P, rk, rv = cfg.get("page", 32), cfg.get("rank_k", 16), cfg.get("rank_v", 14)
    sink, win, bits, zl = cfg.get("sink", 32), cfg.get("window", 128), cfg.get("bits", 16), cfg.get("zlib", 0)

    def enc(t):
        if bits >= 16:
            return {"x": t.half()}
        q, s = _qrow(t.float(), bits)
        return {"q": _pack4(q) if bits == 4 else q, "s": s, "n": t.shape[-1]}

    def dec(d):
        if "x" in d:
            return d["x"].float()
        q = _unpack4(d["q"], d["n"]) if d["q"].dtype == torch.uint8 else d["q"]
        return q.float() * d["s"].float()

    class KVCompressor:
        query_window = 64

        def __init__(self, model=None, tokenizer=None):
            pass

        def compress(self, kv, queries, info):
            layers = []
            for k, v in kv:
                T = k.shape[2]
                n_pages = max(0, (T - sink - win) // P)
                a, b = sink, sink + n_pages * P
                e = {"T": T, "a": a, "b": b, "dtype": str(k.dtype)}
                e["dense"] = torch.cat([k[:, :, :a], k[:, :, b:]], dim=2).clone(), torch.cat([v[:, :, :a], v[:, :, b:]], dim=2).clone()
                if n_pages:
                    for name, x, r in (("k", k, rk), ("v", v, rv)):
                        pg = x[0, :, a:b].float().reshape(x.shape[1] * n_pages, P, x.shape[3])
                        L, R = _factor(pg, r)
                        e[name] = {"L": enc(L), "R": enc(R), "shape": (x.shape[1], n_pages)}
                layers.append(e)
            out = {"layers": layers}
            return entropy.wrap(out, zl) if zl else out

        def decompress(self, c):
            c = entropy.unwrap(c) if zl else c
            res = []
            for e in c["layers"]:
                kd, vd = e["dense"]
                a = e["a"]
                parts = []
                for name, dn in (("k", kd), ("v", vd)):
                    if name in e:
                        H, npg = e[name]["shape"]
                        x = (dec(e[name]["L"]) @ dec(e[name]["R"])).reshape(1, H, npg * P, -1).to(dn.dtype).to(dn.device)
                        parts.append(torch.cat([dn[:, :, :a], x, dn[:, :, a:]], dim=2))
                    else:
                        parts.append(dn)
                res.append((parts[0], parts[1]))
            return res

    return KVCompressor

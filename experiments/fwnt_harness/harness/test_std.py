"""Model-free tests of std/compress.py: attention output of a new query against the original KV vs the
decompressed KV (permutation-invariant, so it checks positions, RoPE round trip, means, masks).

  .venv/bin/python -m harness.test_std
"""

import io
import os

import torch

from harness.common import load_submission


def attn_out(layers, q, S):
    """q [Hq, D] at position S (already RoPE'd); layers as returned by decompress -> [L, Hq, D]."""
    outs = []
    for item in layers:
        k, v = item[0][0].float(), item[1][0].float()  # [Hkv, T, D]
        m = item[2][0] if len(item) == 3 else torch.ones(k.shape[:2], dtype=torch.bool, device=k.device)
        G = q.shape[0] // k.shape[0]
        kk, vv, mm = k.repeat_interleave(G, 0), v.repeat_interleave(G, 0), m.repeat_interleave(G, 0)
        w = (kk @ q[:, :, None])[..., 0] * q.shape[1] ** -0.5
        w = w.masked_fill(~mm, float("-inf")).softmax(-1)
        outs.append((w[..., None] * vv).sum(1))
    return torch.stack(outs)


def rope(x, pos, theta=1e6):
    D = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, D, 2).float() / D))
    f = pos.float()[:, None] * inv[None]
    emb = torch.cat([f, f], -1)
    h = D // 2
    return x * emb.cos() + torch.cat([-x[..., h:], x[..., :h]], -1) * emb.sin()


def make(L=3, Hkv=8, Hq=32, S=700, D=128, W=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(S)
    kv = []
    for _ in range(L):
        base = torch.randn(Hkv, 1, D, generator=g) * 2.0  # shared per-head component, like real keys
        k = rope(base + torch.randn(Hkv, S, D, generator=g), pos)
        v = torch.randn(Hkv, S, D, generator=g)
        kv.append((k[None].bfloat16().cuda(), v[None].bfloat16().cuda()))
    q = [rope(torch.randn(Hq, W, D, generator=g), pos[S - W:])[None].bfloat16().cuda() for _ in range(L)]
    qnew = rope(torch.randn(Hq, D, generator=g), torch.full((Hq,), S)).cuda()
    return kv, q, qnew


def run(env, label):
    for k, v in env.items():
        os.environ[k] = v
    mod = load_submission("std/compress.py")
    comp = mod.KVCompressor(None, None)
    kv, q, qnew = make()
    S = kv[0][0].shape[2]
    obj = comp.compress(kv, q, {"context_length": S})
    buf = io.BytesIO()
    torch.save(obj, buf)
    size = buf.tell()
    obj2 = torch.load(io.BytesIO(buf.getvalue()), weights_only=False)
    fresh = mod.KVCompressor(None, None)
    layers = fresh.decompress(obj2)
    ref = attn_out([(k, v) for k, v in kv], qnew, S)
    out = attn_out(layers, qnew, S)
    err = ((out - ref).norm() / ref.norm()).item()
    orig = sum(k.numel() * 2 * 2 for k, _ in kv)
    lens = [x[0].shape[2] for x in layers]
    print(f"{label:<28} CR={orig/size:7.2f} attn_out_rel_err={err:.4f} L per layer={lens} masks={sum(len(x)==3 for x in layers)}")
    for k in env:
        del os.environ[k]
    if label.startswith("default"):  # the submitted form: plain (k, v), one length for all layers
        assert all(len(x) == 2 for x in layers) and len(set(lens)) == 1, (lens, [len(x) for x in layers])
    return err


def test_spread():
    c = load_submission("std/compress.py").KVCompressor(None, None)
    c.after, c.before, c.tail, c.tail_w = 2, 1, 5, 0.5
    p = torch.zeros(1, 20)
    p[0, 10] = 1.0
    want = torch.zeros(20)
    want[9:13] = 1.0    # t - 2 <= 10 <= t + 1
    want[13:16] = 0.5   # t - 5 <= 10 <= t, outside the full-weight window
    assert torch.equal(c._spread(p)[0], want), c._spread(p)[0]


def tc_assets(path, L=3, Hkv=8, D=128):
    """Fake transform-coding assets: zero means, a random orthonormal basis, decaying variances."""
    g = torch.Generator().manual_seed(3)
    Q = torch.linalg.qr(torch.randn(L * Hkv * 2, D, D, generator=g))[0].view(2, L, Hkv, D, D)
    lam = (2.0 ** -torch.arange(D).float() / 8).expand(L, Hkv, D).contiguous()
    torch.save({"hidden_size": -1, "mu_k": torch.zeros(L, Hkv, D).half(), "mu_v": torch.zeros(L, Hkv, D).half(),
                "tc_Fk": Q[0], "tc_lk": lam, "tc_Fv": Q[1], "tc_lv": lam}, path)


if __name__ == "__main__":
    test_spread()
    import tempfile
    tcp = os.path.join(tempfile.mkdtemp(), "assets_tc.pt")
    tc_assets(tcp)
    e = run({"KVS_ASSETS": tcp, "KVS_KEEP": "1.0", "KVS_TCBITS": "8:8", "KVS_RBITS": "8:8", "KVS_RTCBITS": ""},
            "TC 8:8, keep all")
    assert e < 0.02, "8-bit transform coding must reproduce attention"
    run({"KVS_ASSETS": tcp, "KVS_KEEP": "1.0", "KVS_TCBITS": "2:2", "KVS_RTCBITS": ""}, "TC 2:2, keep all")
    run({"KVS_ASSETS": tcp, "KVS_TCBITS": "1.5:2"}, "default + TC 1.5:2")
    run({"KVS_ASSETS": tcp}, "default (K TC 1.5, recent K TC 3)")
    e = run({"KVS_ASSETS": tcp, "KVS_KEEP": "1.0", "KVS_TCBITS": "8:8", "KVS_RTCBITS": "8:8"}, "TC 8:8 + recent TC 8:8")
    assert e < 0.02, e
    run({"KVS_ASSETS": tcp, "KVS_TCBITS": "1.25:1.75", "KVS_RTCBITS": "3:3"}, "default + TC 1.25:1.75, recent 3:3")
    run({"KVS_ASSETS": tcp, "KVS_KEEP": "0.0", "KVS_TCBITS": "1:1", "KVS_RTCBITS": "2:2"}, "recent TC only")
    e = run({"KVS_ASSETS": tcp, "KVS_KEEP": "1.0", "KVS_TCBITS": "8:0", "KVS_RTCBITS": "8:0", "KVS_BITS": "8:8",
             "KVS_RBITS": "8:8"}, "K TC 8 + V Hadamard 8")
    assert e < 0.02, e
    run({"KVS_ASSETS": tcp, "KVS_TCBITS": "1.5:0", "KVS_RTCBITS": "2:0"}, "K TC 1.5/2, V Hadamard")
    base = {"KVS_ASSETS": "/nonexistent"}
    e = run(dict(base, KVS_KEEP="1.0", KVS_BITS="8:8", KVS_RBITS="8:8"), "keep all, 8-bit")
    assert e < 0.02, "8-bit keep-all must reproduce attention"
    run(dict(base, KVS_KEEP="1.0", KVS_BITS="4:4", KVS_RBITS="4:4"), "keep all, 4:4")
    run(dict(base), "default settings")
    e0 = run(dict(base, KVS_KEEP="1.0", KVS_BITS="2:2", KVS_HI="0"), "keep all, 2:2")
    e1 = run(dict(base, KVS_KEEP="1.0", KVS_BITS="2:2", KVS_HI="0.5", KVS_HBITS="8:8"), "keep all, half 8:8")
    e2 = run(dict(base, KVS_KEEP="1.0", KVS_BITS="2:2", KVS_HI="1.0", KVS_HBITS="8:8", KVS_RBITS="8:8"),
             "keep all, all hi 8:8")
    assert e1 < e0 and e2 < 0.02, "high tier must reduce the error; all-high 8-bit must reproduce attention"
    run(dict(base, KVS_UNIFORM="0"), "head-adaptive (mask)")
    run(dict(base, KVS_KEEP="0.05", KVS_BITS="4:2"), "5%, 4:2")
    run(dict(base, KVS_KEEP="0.0"), "sinks + recent only")
    run(dict(base, KVS_LZMA="0"), "default, no LZMA")
    print("ok")

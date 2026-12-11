"""Model-free checks of compress.py's codec: bit packing, quantization error, blob round trip.

  .venv/bin/python -m harness.test_codec
"""

import io
import types

import torch

from harness.common import load_submission


class FakeCfg:
    num_hidden_layers = 4
    num_key_value_heads = 8
    num_attention_heads = 32
    head_dim = 128
    hidden_size = 4096


class FakeTok:
    unk_token_id = None
    eos_token_id = 7

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": 7, "<|endoftext|>": 8}[t]


def main():
    mod = load_submission("compress.py")
    torch.manual_seed(0)
    dev = "cuda"
    for bits in (2, 3, 4, 8):
        c = torch.randint(0, 2 ** bits, (1001,), dtype=torch.uint8, device=dev)
        p = mod._pack(c, bits)
        assert p.numel() == mod._packed_len(1001, bits), bits
        assert torch.equal(mod._unpack(p, bits, 1001), c), f"pack round trip failed for {bits} bits"
    print("pack/unpack ok")

    model = types.SimpleNamespace(config=FakeCfg(), generation_config=types.SimpleNamespace(eos_token_id=[7, 8]))
    comp = mod.KVCompressor(model, FakeTok())
    R = comp.rot
    assert torch.allclose(R @ R.T, torch.eye(128, device=dev), atol=1e-5), "rotation not orthonormal"
    x = torch.randn(4096, 128, device=dev) * torch.linspace(0.2, 5, 128, device=dev)  # anisotropic
    x[:, 7] += 20  # outlier channel
    for bits in (2, 3, 4, 8):
        y = x @ R
        cq, s = comp._quant(y, bits)
        xr = comp._dequant(cq, s, bits)
        rel = ((xr - x).norm(dim=1) / x.norm(dim=1)).mean().item()
        print(f"{bits}-bit relative L2 error {rel:.4f}")

    S, L, Hkv, D = 3000, 4, 8, 128
    kv = [(torch.randn(1, Hkv, S, D, device=dev, dtype=torch.bfloat16),
           torch.randn(1, Hkv, S, D, device=dev, dtype=torch.bfloat16)) for _ in range(L)]
    scores = torch.rand(L, Hkv, S, device=dev)
    scores[:, :, 0] = float("-inf")
    scores[0, 3] *= 5  # make one head take more tokens
    order = scores.flatten().argsort(descending=True)
    N = 500
    cases = [[(N, 4, 4)], [(N, 3, 2)], [(N, 8, 8)], [(25, 8, 8), (N - 25, 4, 4)], [(5, 8, 8), (N - 5, 2, 2)]]
    for tiers in cases:
        bk, bv = tiers[-1][1:]
        for lz in (True, False):
            blob = comp._build(kv, order, tiers, S)
            if lz:
                blob = comp._entropy_code(blob, 100.0)
            buf = io.BytesIO()
            torch.save(comp._wrap(blob), buf)
            assert len(buf.getvalue()) < len(blob) + 2048, "torch.save overhead too large"
            layers = comp.decompress(torch.load(io.BytesIO(buf.getvalue()), weights_only=True))
            assert len(layers) == L
            kept = 0
            for li, item in enumerate(layers):
                k, v = item[0], item[1]
                assert k.dtype == torch.bfloat16 and k.shape[:2] == (1, Hkv) and k.shape[3] == D
                if len(item) == 3:
                    m = item[2]
                    assert m.dtype == torch.bool and m.shape == (1, Hkv, k.shape[2])
                    kept += int(m.sum())
                else:
                    kept += Hkv * k.shape[2]
                # sink must come back first in every head
                err = (k[0, :, 0].float() - kv[li][0][0, :, 0].float()).norm() / kv[li][0][0, :, 0].float().norm()
                assert err < 0.05, f"sink error {err}"
            assert kept == N + L * Hkv, (kept, N + L * Hkv)
            print(f"blob {tiers} lzma={lz}: {len(blob)} bytes, torch.save {len(buf.getvalue())} bytes, "
                  f"{8 * len(blob) / ((N + L * Hkv) * 2 * D):.3f} bits/element")
    # selected entries must match the originals (up to quantization error), tier by tier,
    # with pre-RoPE keys and per-head means subtracted
    comp.mu_k = torch.randn(L * Hkv, D, device=dev) * 0.3
    comp.mu_v = torch.randn(L * Hkv, D, device=dev) * 0.3
    tiers = [(120, 8, 8), (N - 120, 8, 8)]
    blob = comp._entropy_code(comp._build(kv, order, tiers, S), 100.0)
    assert blob[4] & 12 == 12, "pre-RoPE / mean flags not set"
    layers = comp.decompress(blob)
    want = {}
    start = 0
    for n, _, _ in tiers:
        idx = order[start:start + n].sort().values
        start += n
        li, h, t = (idx // S // Hkv).tolist(), (idx // S % Hkv).tolist(), (idx % S).tolist()
        for a, b_, c_ in zip(li, h, t):
            want.setdefault((a, b_), []).append((kv[a][0][0, b_, c_].float(), kv[a][1][0, b_, c_].float()))
    for (a, b_), vecs in want.items():
        for j, which in ((0, 0), (1, 1)):
            got = layers[a][which][0, b_, 1:1 + len(vecs)].float()
            ref = torch.stack([v[j] for v in vecs])
            assert ((got - ref).norm(dim=1) / ref.norm(dim=1)).max() < 0.02, (a, b_, which)
    print("selection order ok")
    print("ALL OK")


if __name__ == "__main__":
    main()

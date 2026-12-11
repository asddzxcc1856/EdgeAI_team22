import torch, pytest
from methods.lib import quant
from methods.registry import CONFIGS, get
from framework.data_generator import build_specs, generate_sample


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_roundtrip(bits):
    if bits == 3:
        pytest.skip("3-bit stored unpacked in uint8 (see notes)")
    c = torch.randint(0, 2 ** bits, (7, 13), dtype=torch.uint8)
    assert torch.equal(quant.unpack(quant.pack(c, bits), bits, c.numel()).view(7, 13), c)


def test_quant_error_bound():
    x = torch.randn(4, 64)
    p, s, z = quant.quantize(x, 4, dim=1)
    xh = quant.dequantize(p, s, z, 4, x.shape)
    assert (xh - x).abs().max() <= (s.float().max() / 2 + 1e-3)


_OBS = [n for n, c in CONFIGS.items() if str(c.get("select", "")).startswith("obs_") or n.startswith("kvzip")]


@pytest.mark.parametrize("name", [n for n in CONFIGS if n not in _OBS])
def test_registry_methods_roundtrip(name):
    spec = build_specs(1, seq_lens=[200], scenarios=["gaussian"], num_layers=36)[0]
    s = generate_sample(spec, layers=[0, 1, 2])
    c = get(name)(None, None)
    out = c.decompress(c.compress(s.kv, s.queries, s.info))
    for (k, v), o_ in zip(s.kv, out):
        rk, rv = o_[0], o_[1]
        if CONFIGS[name].get("exact"):
            assert rk.shape == rv.shape and rk.shape[:2] == k.shape[:2] and 1 <= rk.shape[2] <= k.shape[2] and rk.dtype == k.dtype
        else:
            assert rk.shape == k.shape and rv.shape == v.shape and rk.dtype == k.dtype
        assert torch.isfinite(rk.float()).all()
    if name == "identity" or name == "kivi_b8":
        assert (out[0][0].float() - s.kv[0][0].float()).abs().max() < 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("name", [n for n in CONFIGS if n not in _OBS])
def test_registry_methods_on_cuda(name):
    spec = build_specs(1, seq_lens=[300], scenarios=["gaussian"], num_layers=36)[0]
    s = generate_sample(spec, layers=[0, 1], device="cuda")
    c = get(name)(None, None)
    out = c.decompress(c.compress(s.kv, s.queries, s.info))
    for (k, v), o_ in zip(s.kv, out):
        rk, rv = o_[0], o_[1]
        assert (rk.shape == k.shape or CONFIGS[name].get("exact")) and rk.device.type == "cuda" and torch.isfinite(rk.float()).all()


def test_observe_prefill_methods_use_observed_scores():
    T = 400
    q = torch.randn(1, 32, T, 128).bfloat16()
    k = torch.randn(1, 8, T, 128).bfloat16()
    v = torch.randn(1, 8, T, 128).bfloat16()
    for name in [n for n in _OBS if not n.startswith("kvzip")]:
        c = get(name)(None, None)
        for l in range(2):
            c.observe_prefill(l, torch.randn(1, T, 4096).bfloat16(), q, k, v)
        out = c.decompress(c.compress([(k, v)] * 2, [q[:, :, -64:]] * 2, {}))
        frac = (out[0][0].abs().sum(-1) > 0).float().mean().item()
        assert abs(frac - CONFIGS[name]["ratio"]) < 0.05

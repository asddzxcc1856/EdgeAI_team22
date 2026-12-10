import dataclasses, torch, pytest
from framework.data_generator import build_specs, generate_sample, SCENARIOS, generate_layer
from framework.data_generator.edge_cases import EDGE_CASES, make_edge_sample
from framework.data_loader.dataset_manager import save_manifest, load_manifest, save_sample, load_sample


def small(n=1, **kw):
    return build_specs(n, base_seed=1, seq_lens=[256], num_layers=36, **kw)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_shapes_dtype_finite(name):
    spec = dataclasses.replace(small()[0], scenario=name)
    s = generate_sample(spec, layers=[0, 35])
    assert s.layers == [0, 35]
    for k, v, q in zip(s.keys, s.values, s.queries):
        assert k.shape == v.shape == (1, 8, 256, 128) and q.shape == (1, 32, 64, 128)
        assert k.dtype == v.dtype == q.dtype == torch.bfloat16
        assert torch.isfinite(k.float()).all() and torch.isfinite(v.float()).all()


def test_reproducible_and_layer_subset_independent():
    spec = small()[0]
    a = generate_sample(spec, layers=[5, 7]); b = generate_sample(spec, layers=[7])
    assert torch.equal(a.keys[1], b.keys[0])
    assert torch.equal(generate_sample(spec, layers=[5]).values[0], a.values[0])


def test_seed_changes_data():
    s0, s1 = small(2)
    assert not torch.equal(generate_layer(s0, 0)[0], generate_layer(s1, 0)[0])


def test_scenarios_differ_statistically():
    base = small()[0]
    std = lambda n: generate_layer(dataclasses.replace(base, scenario=n), 0)[0].float().std().item()
    assert std("large_scale") > 100 * std("tiny_scale")
    k = generate_layer(dataclasses.replace(base, scenario="sparse"), 0)[0].float()
    assert (k == 0).float().mean() > 0.8
    ld = lambda l: generate_layer(dataclasses.replace(base, scenario="layer_dependent"), l)[0].float().std().item()
    assert ld(35) > 3 * ld(0)


def test_manifest_and_sample_roundtrip(tmp_path):
    specs = build_specs(50, base_seed=3)
    d = save_manifest(specs, tmp_path / "m.json")
    assert load_manifest(tmp_path / "m.json") == specs
    assert specs == build_specs(50, base_seed=3)
    assert all(4096 <= s.seq_len <= 16384 for s in specs)
    s = generate_sample(small()[0], layers=[0])
    save_sample(s, tmp_path / "s.pt")
    r = load_sample(tmp_path / "s.pt")
    assert torch.equal(r.keys[0], s.keys[0]) and r.spec == s.spec


@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_edge_cases(case):
    s = make_edge_sample(small()[0], case, layers=[0])
    assert s.keys[0].shape == (1, 8, 256, 128)

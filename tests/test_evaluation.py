import json, textwrap, torch, pytest
from framework.evaluation.serialization import serialized_size, kv_nbytes
from framework.evaluation.reconstruction import tensor_metrics
from framework.evaluation.numerical import attention_metrics
from framework.evaluation.generation import score_answer, official_performance, logits_divergence
from framework.evaluation.compression import compression_ratio, sample_violations
from framework.benchmark.benchmark_runner import run
from framework.benchmark.report_generator import aggregate, load


def test_serialized_size_counts_full_storage_of_views():
    big = torch.zeros(1000, 1000)
    assert serialized_size(big[:10]) > 3_000_000      # view still pays for the whole storage
    assert serialized_size(big[:10].clone()) < 50_000


def test_tensor_metrics_known_values():
    a = torch.ones(4, 4); b = a * 1.1
    m = tensor_metrics(a, b)
    assert m["mse"] == pytest.approx(0.01, rel=1e-3) and m["max_abs"] == pytest.approx(0.1, rel=1e-3)
    assert m["rel_err"] == pytest.approx(0.1, rel=1e-3) and m["cosine"] == pytest.approx(1.0)
    assert not tensor_metrics(a, torch.full_like(a, float("nan")))["finite"]


def test_attention_identity_zero_and_perturbation_positive():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 8, 4, 16, generator=g); k = torch.randn(1, 2, 32, 16, generator=g); v = torch.randn(1, 2, 32, 16, generator=g)
    z = attention_metrics([q], [(k, v)], [(k, v)])
    assert z["out_mse"] == 0 and z["attn_kl"] == pytest.approx(0, abs=1e-9)
    p = attention_metrics([q], [(k, v)], [(k + 0.5 * torch.randn_like(k), v)])
    assert p["attn_kl"] > 0 and p["out_rel_err"] > 0


def test_scoring_and_ratio():
    assert score_answer("The answer is PARIS.", ["paris"]) == 1.0
    assert score_answer("x", ["a", "b"]) == 0.0
    assert official_performance([1, 0.5], [1, 1]) == 75.0
    assert compression_ratio([100, 100], [10, 40]) == 4.0       # ratio of sums, not mean of ratios
    assert sample_violations(100, 250, 1) and sample_violations(100, 10, 61) and not sample_violations(100, 10, 1)
    assert logits_divergence(torch.randn(3, 10), torch.zeros(3, 10) + 0)["kl"] >= 0


def _method(tmp_path, body):
    p = tmp_path / "m.py"; p.write_text(textwrap.dedent(body)); return p


def _run(tmp_path, p):
    d = run(p, n=2, seq_lens=[256], scenarios=["gaussian"], layers=[0, 1], results_dir=tmp_path / "res", name="t")
    return aggregate(load(d)), load(d)


def test_lossy_int8_method(tmp_path):
    p = _method(tmp_path, """
        import torch
        class KVCompressor:
            def __init__(self, model, tokenizer): pass
            def compress(self, kv, queries, info):
                out = []
                for k, v in kv:
                    ks, vs = k.float().abs().amax()/127, v.float().abs().amax()/127
                    out.append(((k.float()/ks).round().to(torch.int8), ks, (v.float()/vs).round().to(torch.int8), vs, k.dtype))
                return out
            def decompress(self, c):
                return [((a.float()*s).to(dt), (b.float()*t).to(dt)) for a, s, b, t, dt in c]
    """)
    agg, rows = _run(tmp_path, p)
    o = agg["overall"]
    assert o["n_success"] == 2 and 1.9 < o["compression_ratio"] < 2.1
    assert 0 < o["key_rel_err"] < 0.05 and o["attn_kl"] >= 0


def test_wrong_shape_reported(tmp_path):
    p = _method(tmp_path, """
        class KVCompressor:
            def __init__(self, m, t): pass
            def compress(self, kv, q, info): return kv
            def decompress(self, c): return [(k[:, :, :10], v[:, :, :10]) for k, v in c]
    """)
    agg, _ = _run(tmp_path, p)
    assert agg["failures"][0]["category"] == "shape_mismatch"


def test_process_isolation_detects_self_state(tmp_path):
    p = _method(tmp_path, """
        class KVCompressor:
            def __init__(self, m, t): self.saved = None
            def compress(self, kv, q, info):
                self.saved = kv
                return "handle"
            def decompress(self, c): return self.saved
    """)
    agg, _ = _run(tmp_path, p)
    assert agg["failures"] and agg["failures"][0]["category"] == "decompress_process_error"

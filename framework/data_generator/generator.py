"""Synthetic Qwen3-8B-shaped KV generator.

Reproducibility: the content of layer L of a sample depends only on
(sample seed, layer index, tensor kind, scenario, seq_len, query_len), never on
which other layers are generated or on the device. So layer subsets, lazy layer
streaming and re-generation from a spec all give identical tensors.

Memory: a full 16K sample is ~2.4 GB in BF16 (36 layers). Use `layers=` for
subsets, `iter_layers` for streaming, or `generate_batch/iter_samples` (one
sample alive at a time).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import Iterator, Optional, Sequence

import torch

from . import distributions as D
from .scenarios import (SCENARIOS, Scenario, NUM_LAYERS, NUM_Q_HEADS, NUM_KV_HEADS,
                        HEAD_DIM, MIN_CTX, MAX_CTX)

KIND_IDS = {"key": 1, "value": 2, "query": 3}


@dataclass(frozen=True)
class SampleSpec:
    """Tiny, JSON-serialisable description that fully determines a sample."""
    sample_id: str
    seed: int
    seq_len: int
    scenario: str
    query_len: int = 64
    num_layers: int = NUM_LAYERS
    num_kv_heads: int = NUM_KV_HEADS
    num_q_heads: int = NUM_Q_HEADS
    head_dim: int = HEAD_DIM
    dtype: str = "bfloat16"

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return SampleSpec(**d)


@dataclass
class KVSample:
    spec: SampleSpec
    layers: list                 # layer indices actually present
    keys: list                   # per layer [1, kv_heads, T, D]
    values: list                 # per layer [1, kv_heads, T, D]
    queries: list                # per layer [1, q_heads, Tq, D]

    @property
    def kv(self):
        """Competition-style list of (k, v) per layer."""
        return list(zip(self.keys, self.values))

    @property
    def info(self):
        s = self.spec
        return {"sample_id": s.sample_id, "seed": s.seed, "seq_len": s.seq_len,
                "query_len": s.query_len, "scenario": s.scenario,
                "layers": self.layers, "num_kv_heads": s.num_kv_heads,
                "num_q_heads": s.num_q_heads, "head_dim": s.head_dim}

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.keys + self.values)


def _mix_seed(*xs: int) -> int:
    h = 0x9E3779B97F4A7C15
    for x in xs:
        h ^= (x + 0x9E3779B97F4A7C15 + (h << 6) + (h >> 2)) & 0xFFFFFFFFFFFFFFFF
        h &= 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFFFFFFFFFF


def _gen(*xs):
    g = torch.Generator(device="cpu")
    g.manual_seed(_mix_seed(*xs))
    return g


def _scenario_id(name: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(name))


def _make_tensor(spec: SampleSpec, sc: Scenario, layer: int, kind: str, n_heads: int, T: int):
    gen = _gen(spec.seed, layer, KIND_IDS[kind], T, _scenario_id(sc.name))
    dist_name = {"key": sc.key_dist, "value": sc.value_dist, "query": sc.query_dist}[kind]
    fn = D.DISTRIBUTIONS[dist_name]
    kw = sc.dist_kwargs if dist_name in ("student_t", "sparse") else {}
    shape = (1, n_heads, T, spec.head_dim)
    x = fn(shape, gen, **kw)

    scale = {"key": sc.key_scale, "value": sc.value_scale, "query": sc.key_scale}[kind]
    # layer dependence: log-linear 1 -> ratio over depth
    lf = (layer / max(1, NUM_LAYERS - 1))
    layer_mult = sc.layer_scale_ratio ** lf
    # head dependence: fixed per (seed, layer, kind) log-uniform in [1/sqrt(s), sqrt(s)]
    hg = _gen(spec.seed, layer, KIND_IDS[kind], 777)
    head_mult = torch.exp((torch.rand(n_heads, generator=hg) - 0.5) * math.log(sc.head_scale_spread))
    x = x * (scale * layer_mult) * head_mult.view(1, n_heads, 1, 1)

    if kind != "query":  # outliers go into K/V only
        if sc.outlier_channel_frac > 0:
            m = torch.rand(1, n_heads, 1, spec.head_dim, generator=gen) < sc.outlier_channel_frac
            x = torch.where(m, x * sc.outlier_mag, x)
        if sc.outlier_token_frac > 0:
            m = torch.rand(1, n_heads, T, 1, generator=gen) < sc.outlier_token_frac
            x = torch.where(m, x * sc.outlier_mag, x)
    return x


def generate_layer(spec: SampleSpec, layer: int, device="cpu", scenario: Optional[Scenario] = None):
    """-> (key, value, query) for one layer, in spec.dtype on `device`."""
    sc = scenario or SCENARIOS[spec.scenario]
    dt = getattr(torch, spec.dtype)
    k = _make_tensor(spec, sc, layer, "key", spec.num_kv_heads, spec.seq_len)
    v = _make_tensor(spec, sc, layer, "value", spec.num_kv_heads, spec.seq_len)
    q = _make_tensor(spec, sc, layer, "query", spec.num_q_heads, spec.query_len)
    return k.to(dt).to(device), v.to(dt).to(device), q.to(dt).to(device)


def iter_layers(spec: SampleSpec, layers: Optional[Sequence[int]] = None, device="cpu"):
    for l in (range(spec.num_layers) if layers is None else layers):
        yield (l, *generate_layer(spec, l, device))


def generate_sample(spec: SampleSpec, layers: Optional[Sequence[int]] = None, device="cpu") -> KVSample:
    layers = list(range(spec.num_layers)) if layers is None else list(layers)
    ks, vs, qs = [], [], []
    for l, k, v, q in iter_layers(spec, layers, device):
        ks.append(k); vs.append(v); qs.append(q)
    return KVSample(spec, layers, ks, vs, qs)


# ---------------------------------------------------------------- spec building
def build_specs(n: int, base_seed: int = 0, seq_lens: Optional[Sequence[int]] = None,
                seq_len_range: tuple = (MIN_CTX, MAX_CTX), scenarios: Optional[Sequence[str]] = None,
                query_len: int = 64, num_layers: int = NUM_LAYERS, prefix: str = "syn") -> list:
    """Deterministic list of n specs. Scenarios cycle round-robin; seq_len is either
    drawn from `seq_lens` (cycling) or uniformly from seq_len_range (multiples of 64)."""
    names = list(scenarios or SCENARIOS)
    rng = random.Random(base_seed)
    specs = []
    for i in range(n):
        if seq_lens:
            T = seq_lens[i % len(seq_lens)]
        else:
            lo, hi = seq_len_range
            T = rng.randint(lo // 64, hi // 64) * 64
        specs.append(SampleSpec(sample_id=f"{prefix}-{base_seed}-{i:06d}",
                                seed=_mix_seed(base_seed, i), seq_len=T,
                                scenario=names[i % len(names)], query_len=query_len,
                                num_layers=num_layers))
    return specs


def generate_batch(specs: Sequence[SampleSpec], layers=None, device="cpu") -> list:
    """Materialise several samples at once (caller is responsible for memory)."""
    return [generate_sample(s, layers, device) for s in specs]


def iter_samples(specs: Sequence[SampleSpec], layers=None, device="cpu") -> Iterator[KVSample]:
    """Stream samples one at a time so only one sample is alive."""
    for s in specs:
        yield generate_sample(s, layers, device)

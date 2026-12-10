"""Edge-case sample transforms (Phase II consumes these; kept next to the generator).

Each transform takes a KVSample and returns a modified copy; `expected` documents
what a correct pipeline should do so tests can state a clear expected outcome.
"""
from __future__ import annotations

import dataclasses
import torch

from .generator import KVSample, SampleSpec, generate_sample


def _map(sample: KVSample, fn) -> KVSample:
    return dataclasses.replace(sample, keys=[fn(k) for k in sample.keys],
                               values=[fn(v) for v in sample.values])


EDGE_CASES = {
    "all_zero":   (lambda x: torch.zeros_like(x), "finite output, no NaN from 0/0 normalisation"),
    "constant":   (lambda x: torch.full_like(x, 0.5), "finite output; zero-range quantisation handled"),
    "tiny":       (lambda x: x * 1e-30, "no underflow-to-NaN"),
    "huge":       (lambda x: x * 1e4, "no overflow to inf in BF16"),
    "nan_inject": (lambda x: x.index_fill(-2, torch.tensor([0]), float("nan")), "defined handling, no crash"),
    "inf_inject": (lambda x: x.index_fill(-2, torch.tensor([0]), float("inf")), "defined handling, no crash"),
}


def make_edge_sample(spec: SampleSpec, case: str, layers=None, device="cpu") -> KVSample:
    fn, _ = EDGE_CASES[case]
    return _map(generate_sample(spec, layers, device), fn)


def edge_specs(base: SampleSpec) -> list:
    """Sequence-length boundary specs: minimum, tiny, query-window edge, 4K, mid, 16K."""
    q = base.query_len
    lens = [1, 2, q - 1, q, q + 1, 4096, 8192, 16384]
    return [dataclasses.replace(base, sample_id=f"{base.sample_id}-len{t}", seq_len=t) for t in lens]

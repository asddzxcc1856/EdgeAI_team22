"""Scenario = a named recipe of distribution + scale + outliers + layer/head dependence.

These are synthetic *testing conditions*, not claims about real Qwen3-8B KV statistics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# Qwen3-8B structure
NUM_LAYERS = 36
NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_DIM = 4096
MIN_CTX, MAX_CTX = 4096, 16384


@dataclass(frozen=True)
class Scenario:
    name: str
    key_dist: str = "normal"
    value_dist: str = "normal"
    query_dist: str = "normal"
    dist_kwargs: dict = field(default_factory=dict)
    key_scale: float = 1.0
    value_scale: float = 1.0
    # outlier injection: fraction of (token) entries / channels scaled by outlier_mag
    outlier_token_frac: float = 0.0
    outlier_channel_frac: float = 0.0
    outlier_mag: float = 20.0
    # layer/head dependence: scale multiplier varies log-linearly across layers
    # (1 -> layer_scale_ratio) and log-uniformly across heads (spread = head_scale_spread)
    layer_scale_ratio: float = 1.0
    head_scale_spread: float = 1.0

    def to_dict(self):
        return asdict(self)


SCENARIOS = {s.name: s for s in [
    Scenario("gaussian"),
    Scenario("uniform", "uniform", "uniform"),
    Scenario("laplace", "laplace", "laplace"),
    Scenario("heavy_tail", "student_t", "student_t", dist_kwargs={"df": 3.0}),
    Scenario("sparse", "sparse", "sparse", dist_kwargs={"density": 0.1}),
    Scenario("bimodal", "bimodal", "bimodal"),
    Scenario("correlated", "correlated", "correlated"),
    Scenario("kv_scale_gap", key_scale=8.0, value_scale=0.5),
    Scenario("channel_outliers", outlier_channel_frac=0.02, outlier_mag=30.0),
    Scenario("token_outliers", outlier_token_frac=0.01, outlier_mag=50.0),
    Scenario("layer_dependent", "laplace", "normal", layer_scale_ratio=16.0),
    Scenario("head_dependent", "normal", "normal", head_scale_spread=16.0),
    Scenario("mixed_realistic_like", "correlated", "laplace", key_scale=4.0,
             outlier_channel_frac=0.03, outlier_mag=15.0,
             layer_scale_ratio=4.0, head_scale_spread=4.0),
    Scenario("tiny_scale", key_scale=1e-3, value_scale=1e-3),
    Scenario("large_scale", key_scale=1e3, value_scale=1e3),
]}

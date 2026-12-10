"""Official-style compression ratio and hard-constraint checks.

CR = sum(original KV bytes) / sum(serialized compressed bytes), aggregated over samples
(NOT the mean of per-sample ratios).
"""
from __future__ import annotations

MAX_SERIALIZED_FACTOR = 2.0      # serialized size <= 2x original
MAX_SAMPLE_SECONDS = 60.0
MAX_ASSETS_BYTES = 100 * 1024 * 1024


def compression_ratio(original_bytes, serialized_bytes) -> float:
    o, s = sum(original_bytes), sum(serialized_bytes)
    return float("nan") if s <= 0 else o / s


def sample_violations(original_bytes: int, serialized_bytes: int, total_seconds: float) -> list:
    v = []
    if serialized_bytes > MAX_SERIALIZED_FACTOR * original_bytes:
        v.append("serialized_size_gt_2x_original")
    if total_seconds > MAX_SAMPLE_SECONDS:
        v.append("runtime_gt_60s")
    return v

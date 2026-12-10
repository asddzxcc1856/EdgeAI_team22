"""Stage timing + peak memory. Each stage is named so reports state what is included."""
from __future__ import annotations

import resource
import time
from contextlib import contextmanager

import torch


def _sync():
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


class StageTimer:
    def __init__(self):
        self.stages = {}

    @contextmanager
    def stage(self, name):
        _sync(); t = time.perf_counter()
        try:
            yield
        finally:
            _sync(); self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t


def cpu_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # Linux: KiB


def reset_gpu_peak():
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def gpu_peak_mb() -> float:
    if torch.cuda.is_available():
        try:
            return torch.cuda.max_memory_allocated() / 2 ** 20
        except Exception:
            pass
    return 0.0

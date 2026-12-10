"""Never-overwrite experiment records: one directory per experiment id."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def _git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class Experiment:
    def __init__(self, name: str, config: dict, results_dir=None):
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        self.dir = Path(results_dir or ROOT / "experiments" / "results") / self.id
        self.dir.mkdir(parents=True, exist_ok=False)          # raises if exists: no overwrite
        meta = {"experiment_id": self.id, "config": config, "git_commit": _git_commit(),
                "torch": torch.__version__, "python": platform.python_version(),
                "cuda_available": torch.cuda.is_available(),
                "level": config.get("level", "tensor/attention (local; NOT official)")}
        (self.dir / "config.json").write_text(json.dumps(meta, indent=1, default=str))
        self._f = open(self.dir / "raw_results.jsonl", "a")

    def log(self, record: dict):
        self._f.write(json.dumps(record, default=str) + "\n"); self._f.flush()

    def close(self):
        self._f.close()

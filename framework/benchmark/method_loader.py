from __future__ import annotations

import importlib.util
from pathlib import Path


def load_compressor_class(path: str):
    """Load class `KVCompressor` from a compress.py-style file (competition interface)."""
    p = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"_method_{p.stem}_{abs(hash(str(p)))}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KVCompressor

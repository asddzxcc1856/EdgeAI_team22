from __future__ import annotations

import importlib.util
from pathlib import Path


def load_compressor_class(path: str):
    """Load class `KVCompressor` from a compress.py-style file (competition interface)."""
    if str(path).startswith("registry:"):
        from methods.registry import get
        return get(str(path)[len("registry:"):])
    p = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"_method_{p.stem}_{abs(hash(str(p)))}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KVCompressor

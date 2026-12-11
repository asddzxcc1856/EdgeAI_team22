"""Flatten a registry method into ONE self-contained compress.py (only `torch`, `math` imports).

usage: python submissions/build_submission.py <registry-name> [out_dir]
Writes <out_dir>/compress.py (required deliverable). assets.pt is OPTIONAL: these methods need no
calibration data, so none is produced (a method that needs one must write it here, <= 100 MiB).
"""
import pprint
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods.registry import CONFIGS, XKV, KVTC, PUZZLE  # noqa: E402

LIB = ROOT / "methods" / "lib"


def _body(name, subs):
    s = (LIB / f"{name}.py").read_text()
    s = re.sub(r'^""".*?"""\n', "", s, count=1, flags=re.S)
    s = re.sub(r"^from __future__.*\n", "", s, flags=re.M)
    s = re.sub(r"^from \. import .*\n", "", s, flags=re.M)
    s = s.replace("import torch\nimport torch.nn.functional as F\n", "").replace("import torch\n", "")
    s = s.replace("import math\n", "")
    for a, b in subs:
        s = re.sub(a, b, s)
    return s


def build_kvtc(name, out_dir):
    import shutil
    parts = name.split("_")
    budget = parts[1]
    kw = {"w": "RECENT", "s": "SINK"}                      # name suffixes: _w<recent tokens>_s<sink tokens>
    extra = "".join(f", {'recent' if p_[0] == 'w' else 'sink'}={int(p_[1:])}" for p_ in parts[2:] if p_[0] in kw)
    src = (ROOT / "methods" / "kvtc" / "kvtc.py").read_text()
    src += (f"\n\n_Impl = make_compressor({budget!r}{extra})\n\n\n"
            "class KVCompressor:\n    query_window = 64\n\n"
            "    def __init__(self, model=None, tokenizer=None):\n        self._impl = _Impl(model, tokenizer)\n\n"
            "    def compress(self, kv, queries, info):\n        return self._impl.compress(kv, queries, info)\n\n"
            "    def decompress(self, compressed):\n        return self._impl.decompress(compressed)\n")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compress.py").write_text(src)
    shutil.copy(ROOT / "methods" / "kvtc" / "assets.pt", out / "assets.pt")
    return out / "compress.py"


def build_puzzle(name, out_dir):
    head = (f'"""Auto-generated from methods/registry.py::{name}."""\nimport zlib\n\nimport torch\n\n')
    body = _body("entropy", [(r"^import zlib\n", "")]) + _body("puzzle", [(r"\bentropy\.", "")])
    out = Path(out_dir) / "compress.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(head + body + f"\n\n_Impl = make_compressor({PUZZLE[name]!r})\n\n\n" + "class KVCompressor:\n    query_window = 64\n\n"
                   "    def __init__(self, model=None, tokenizer=None):\n        self._impl = _Impl(model, tokenizer)\n\n"
                   "    def compress(self, kv, queries, info):\n        return self._impl.compress(kv, queries, info)\n\n"
                   "    def decompress(self, compressed):\n        return self._impl.decompress(compressed)\n")
    return out


def build(name, out_dir):
    if name.startswith("kvtc_a"):
        return build_kvtc(name, out_dir)
    if name in PUZZLE:
        return build_puzzle(name, out_dir)
    if name in KVTC:
        return build_kvtc(name, out_dir)
    xk = name in XKV
    cfg = XKV[name] if xk else CONFIGS[name]
    head = (f'"""Auto-generated from methods/registry.py::{name}. Do not edit; rebuild with build_submission.py."""\n'
            "import math\nimport zlib\n\nimport torch\nimport torch.nn.functional as F\n\n")
    ent = _body("entropy", [(r"^import zlib\n", "")])
    if xk:
        core = [_body("quant", []), ent, _body("xkv", [(r"\bquant\.", ""), (r"\bentropy\.", "")])]
    else:
        core = [_body("quant", []), ent,
                _body("kvcodec", [(r"\bQ\.", ""), (r"def encode\(", "def kv_encode("), (r"def decode\(", "def kv_decode(")]),
                _body("evict", []),
                *([_body("kvzip", [])] if cfg.get("select") == "obs_kvzip" else []),
                _body("compressor", [(r"(?m)^[ ]*from \. import kvzip\n", ""), (r"\bkvzip\.", ""), (r"kvcodec\.encode", "kv_encode"), (r"kvcodec\.decode", "kv_decode"),
                                     (r"\bevict\.", ""), (r"\bentropy\.", "")])]
    parts = [
        head, *core,
        f"\n\n_Impl = make_compressor({pprint.pformat(cfg)})\n\n\n"
        "class KVCompressor:\n"
        "    query_window = 64\n\n"
        "    def __init__(self, model=None, tokenizer=None):\n"
        "        self._impl = _Impl(model, tokenizer)\n\n"
        + ("    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):\n"
           "        self._impl.observe_prefill(layer_idx, hidden_states, queries, keys, values)\n\n"
           if str(cfg.get("select", "")).startswith("obs_") else "") +
        "    def compress(self, kv, queries, info):\n"
        "        return self._impl.compress(kv, queries, info)\n\n"
        "    def decompress(self, compressed):\n"
        "        return self._impl.decompress(compressed)\n",
    ]
    out = Path(out_dir) / "compress.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    if cfg.get("select") in ("obs_kvzap", "obs_kvzapmlp", "obs_fastkvzip"):
        import shutil
        sub = {"obs_kvzap": "kvzap", "obs_kvzapmlp": "kvzap_mlp", "obs_fastkvzip": "fastkvzip"}[cfg["select"]]
        shutil.copy(ROOT / "methods" / sub / "assets.pt", out.parent / "assets.pt")
    return out


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / "submissions" / sys.argv[1]))

"""Static policy check for uploaded compress.py (a LINT, not a sandbox).

Submitted code is executed on the host machine -> only accept it from trusted teammates (token auth).
Edit ALLOWED_IMPORTS to mirror the competition's permitted packages."""
from __future__ import annotations

import ast

MAX_PY_BYTES = 512 * 1024
MAX_ASSETS_BYTES = 100 * 1024 * 1024
ALLOWED_IMPORTS = {"torch", "math", "typing", "collections", "itertools", "functools", "dataclasses",
                   "enum", "struct", "io", "copy", "heapq", "bisect", "numpy", "__future__", "random", "zlib", "os"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
BANNED_ATTRS = {"__subclasses__", "__globals__", "__builtins__", "__class__", "__bases__", "__mro__"}


def check_source(src: str) -> list:
    """-> list of human-readable problems (empty = OK)."""
    if len(src.encode()) > MAX_PY_BYTES:
        return [f"compress.py larger than {MAX_PY_BYTES} bytes"]
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    errs = []
    cls = None
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    errs.append(f"line {n.lineno}: import '{a.name}' not allowed")
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                errs.append(f"line {n.lineno}: import from '{'.' * n.level}{n.module}' not allowed")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BANNED_CALLS:
            errs.append(f"line {n.lineno}: call to '{n.func.id}' not allowed")
        elif isinstance(n, ast.Attribute) and n.attr in BANNED_ATTRS:
            errs.append(f"line {n.lineno}: attribute '{n.attr}' not allowed")
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name == "KVCompressor":
            cls = n
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "KVCompressor" for t in n.targets):
            return errs            # `KVCompressor = factory(...)` form: interface checked at runtime
    if cls is None:
        errs.append("no top-level class KVCompressor")
    else:
        methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
        for need, nargs in (("__init__", 3), ("compress", 4), ("decompress", 2)):
            if need not in methods:
                errs.append(f"KVCompressor.{need} missing")
            elif len(methods[need].args.args) < nargs and not methods[need].args.vararg:
                errs.append(f"KVCompressor.{need} needs at least {nargs - 1} parameters after self")
    return errs

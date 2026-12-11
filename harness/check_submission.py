"""Pre-upload checks mirroring the grader's upload validation, then copy to submissions/<name>/.

python harness/check_submission.py methods/oracle__v4c40/compress.py <name>
"""
import ast
import os
import shutil
import sys
import sysconfig

ALLOWED = {"torch", "triton", "transformers", "tokenizers", "safetensors", "accelerate", "huggingface_hub", "numpy"}
STDLIB = set(sys.stdlib_module_names)

src_path, name = sys.argv[1], sys.argv[2]
raw = open(src_path, "rb").read()
problems = []
if len(raw) > 1024 * 1024:
    problems.append(f"file too large: {len(raw)} bytes")
try:
    src = raw.decode("utf-8")
except UnicodeDecodeError:
    problems.append("not UTF-8")
    src = raw.decode("utf-8", "replace")
tree = ast.parse(src)
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for a in node.names:
            top = a.name.split(".")[0]
            if top not in ALLOWED and top not in STDLIB:
                problems.append(f"disallowed import {a.name} (line {node.lineno})")
    elif isinstance(node, ast.ImportFrom):
        if node.level and node.level > 0:
            problems.append(f"relative import (line {node.lineno})")
        top = (node.module or "").split(".")[0]
        if top not in ALLOWED and top not in STDLIB:
            problems.append(f"disallowed import from {node.module} (line {node.lineno})")
    elif isinstance(node, ast.Call):
        f = node.func
        fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if fname in ("__import__", "import_module"):
            problems.append(f"dynamic import (line {node.lineno})")
if not any(isinstance(n, ast.ClassDef) and n.name == "KVCompressor" for n in tree.body):
    problems.append("no top-level class KVCompressor")
if problems:
    print("FAIL:\n  " + "\n  ".join(problems))
    sys.exit(1)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dst = f"{root}/submissions/{name}"
os.makedirs(dst, exist_ok=True)
shutil.copy(src_path, f"{dst}/compress.py")
print(f"OK: {len(raw)} bytes, imports fine -> {dst}/compress.py")
asset = os.path.join(os.path.dirname(os.path.abspath(src_path)), "assets.pt")
if os.path.exists(asset):
    sz = os.path.getsize(os.path.realpath(asset))
    if sz > 100 * 1024 * 1024:
        print(f"FAIL: assets.pt too large: {sz} bytes")
        sys.exit(1)
    shutil.copy(os.path.realpath(asset), f"{dst}/assets.pt")
    print(f"OK: assets.pt {sz / 2**20:.1f} MiB -> {dst}/assets.pt")

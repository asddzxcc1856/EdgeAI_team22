"""Build a submission folder from kvtc2/compress.py with the given defaults baked in.

    python -m harness.make_kvtc2_sub submission_kvtc2_t20 bk=0.5 bv=0.5 tier=0.2 bk_hi=1.5 bv_hi=1.5 evict=0

Every KVT2_* default is replaced by a literal; the local-only score cache and the torch-scoring switch are disabled.
"""
import ast
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {"bk": "KVT2_BK", "bv": "KVT2_BV", "sink": "KVT2_SINK", "recent": "KVT2_RECENT", "kw": "KVT2_KW",
       "vw": "KVT2_VW", "tier": "KVT2_TIER", "bk_hi": "KVT2_BKHI", "bv_hi": "KVT2_BVHI", "evict": "KVT2_EVICT",
       "tier_global": "KVT2_TGLOBAL"}
ALLOWED = {"math", "os", "torch", "triton", "triton.language"}


def main():
    out = os.path.join(ROOT, sys.argv[1])
    cfg = dict(a.split("=", 1) for a in sys.argv[2:])
    src = open(os.path.join(ROOT, "kvtc2", "compress.py"), encoding="utf-8").read()
    for k, v in cfg.items():
        name = ENV[k]
        pat = re.compile(r'e\("%s", "[^"]*"\)' % name)
        assert len(pat.findall(src)) == 1, name
        src = pat.sub('"%s"' % v, src)
    for flag in ("KVT2_SCORE_CACHE", "KVT2_TORCH_SCORE"):
        pat = 'os.environ.get("%s") == "1"' % flag
        assert src.count(pat) == 1, flag
        src = src.replace(pat, "False")
    src = src.replace('os.environ.get("KVT2_ASSETS") or ', "")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name in ALLOWED, a.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module in ALLOWED, node.module
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "compress.py"), "w", encoding="utf-8") as f:
        f.write("# config: " + " ".join(sys.argv[2:]) + "\n" + src)
    shutil.copyfile(os.path.join(ROOT, "kvtc2", "assets.pt"), os.path.join(out, "assets.pt"))
    print(out, cfg, os.path.getsize(os.path.join(out, "assets.pt")) / 2**20, "MiB assets")


if __name__ == "__main__":
    main()

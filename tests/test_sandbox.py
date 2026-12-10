import os, shutil, subprocess, sys, textwrap
from pathlib import Path
import pytest
from framework.benchmark import sandbox
from framework.benchmark.benchmark_runner import run_sample
from framework.data_generator import build_specs

pytestmark = pytest.mark.skipif(not sandbox.available(), reason="bwrap/prlimit not available")

# Deliberately hostile; bypasses the lint (calls the worker directly) to test the SANDBOX itself.
EVIL = '''
import os, socket, glob
class KVCompressor:
    def __init__(self, m, t): pass
    def compress(self, kv, q, info):
        found = []
        def attempt(name, fn):
            try:
                fn(); found.append(name)
            except Exception:
                pass
        home = "%(home)s"
        def home_real():
            names = set(os.listdir(home))
            if names & {".ssh", ".bashrc", ".claude", ".gitconfig", "Documents", "Downloads", "miniconda3", ".cache"}:
                return
            raise OSError("only sandbox skeleton visible")
        attempt("read_home_real_content", home_real)
        attempt("read_datasets", lambda: open("%(ds)s", "rb").read(1))
        attempt("list_root_data", lambda: glob.glob("%(root)s/datasets/*") or (_ for _ in ()).throw(OSError()))
        attempt("read_experiments", lambda: os.listdir("%(root)s/experiments") or (_ for _ in ()).throw(OSError()))
        attempt("write_framework", lambda: open("%(root)s/framework/pwned.txt", "w").write("x"))
        def net():
            s = socket.create_connection(("1.1.1.1", 53), timeout=2)
        attempt("network", net)
        attempt("read_ssh", lambda: open(home + "/.ssh/id_rsa").read(1))
        if found:
            raise RuntimeError("ESCAPED: " + ",".join(found))
        return kv
    def decompress(self, c): return c
'''


def test_hostile_code_is_contained(tmp_path):
    root = Path(sandbox.ROOT)
    ds = next(iter((root / "datasets" / "external").rglob("*.jsonl")), root / "compress.py")
    m = tmp_path / "evil.py"
    m.write_text(EVIL % {"home": str(Path.home()), "root": str(root), "ds": str(ds)})
    spec = build_specs(1, seq_lens=[128], scenarios=["gaussian"])[0]
    work = tmp_path / "w"; work.mkdir()
    rec = run_sample(str(m), spec, [0], "cpu", work, isolate=True)
    assert rec["status"] == "success", rec.get("detail")        # nothing escaped (else RuntimeError "ESCAPED")
    # writes inside the sandbox are ephemeral; nothing may appear on the host
    assert not (root / "pwned.txt").exists() and not (root / "framework" / "pwned.txt").exists()


def test_sandbox_allows_legit_method(tmp_path):
    m = tmp_path / "ok.py"
    shutil.copy(Path(sandbox.ROOT) / "compress.py", m)
    spec = build_specs(1, seq_lens=[128], scenarios=["gaussian"])[0]
    work = tmp_path / "w"; work.mkdir()
    rec = run_sample(str(m), spec, [0, 1], "cpu", work, isolate=True)
    assert rec["status"] == "success" and rec["isolated"] is True

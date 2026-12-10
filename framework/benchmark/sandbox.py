"""bubblewrap sandbox for UNTRUSTED submitted code (compress/decompress run only inside it).

Inside: no network, own pid/ipc/uts/user namespaces, read-only system + python + `framework/` + `methods/`,
fresh tmpfs /tmp, NO access to $HOME, datasets, experiments, SSH keys, or the GPU/model (CPU only).
Writable: only the per-call work directory. Plus CPU-time and file-size rlimits.
Not a hard security boundary against kernel exploits, but blocks the practical attacks
(reading data/answers, exfiltrating over the network, modifying the host)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT

_PY_BASE = Path(sys.executable).resolve().parents[1]          # interpreter install dir (follows venv symlink)


def available() -> bool:
    return shutil.which("bwrap") is not None and shutil.which("prlimit") is not None


def wrap(cmd: list, workdir: Path, cpu_seconds: int = 900, max_file_bytes: int = 6 * 2 ** 30) -> list:
    ro = [str(ROOT / "framework"), str(ROOT / "methods"), str(ROOT / ".venv"), str(_PY_BASE)]
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/bin", "/bin",
            "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for p in dict.fromkeys(ro):                                   # unique, keep order
        args += ["--ro-bind", p, p]
    args += ["--bind", str(workdir), str(workdir), "--chdir", str(ROOT),
             "--setenv", "PYTHONPATH", str(ROOT), "--setenv", "HOME", "/tmp",
             "--setenv", "OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)),
             "--setenv", "CUDA_VISIBLE_DEVICES", ""]
    return ["prlimit", f"--cpu={cpu_seconds}", f"--fsize={max_file_bytes}", "--"] + args + cmd

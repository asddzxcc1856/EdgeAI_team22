"""Directory-backed submission store + leaderboard. Never overwrites: every upload gets a new id."""
from __future__ import annotations

import io
import json
import re
import threading
import time
import zipfile
from pathlib import Path

from framework.benchmark.experiment_manager import ROOT
from framework.submission import policy

BASE = ROOT / "submissions"
INBOX = BASE / "inbox"
LEADERBOARD = BASE / "leaderboard.json"
TOKENS = BASE / "tokens.json"
_lock = threading.Lock()
_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def clean(s: str, n=40) -> str:
    return _SAFE.sub("_", s)[:n] or "x"


def load_tokens() -> dict:
    return json.loads(TOKENS.read_text()) if TOKENS.exists() else {}


def add_submission(member: str, name: str, zip_bytes: bytes) -> dict:
    """Validate and enqueue. Raises ValueError with a user-readable message on rejection."""
    try:
        z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        raise ValueError("body is not a zip file")
    names = {i.filename: i for i in z.infolist()}
    if not set(names) <= {"compress.py", "assets.pt"} or "compress.py" not in names:
        raise ValueError("zip must contain compress.py (required) and optionally assets.pt, at top level only")
    src = z.read("compress.py").decode("utf-8", "replace") if names["compress.py"].file_size <= policy.MAX_PY_BYTES else None
    if src is None:
        raise ValueError(f"compress.py larger than {policy.MAX_PY_BYTES} bytes")
    if "assets.pt" in names and names["assets.pt"].file_size > policy.MAX_ASSETS_BYTES:
        raise ValueError("assets.pt larger than 100 MiB")
    problems = policy.check_source(src)
    if problems:
        raise ValueError("policy check failed:\n" + "\n".join(problems))
    sid = f"{time.strftime('%Y%m%d-%H%M%S')}-{clean(member, 20)}-{clean(name)}"
    d = INBOX / sid
    with _lock:
        d.mkdir(parents=True, exist_ok=False)
        for n in names:
            (d / n).write_bytes(z.read(n))
        meta = {"id": sid, "member": member, "name": name, "status": "queued", "submitted": time.time(),
                "has_assets": "assets.pt" in names}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def get_meta(sid: str) -> dict | None:
    p = INBOX / clean(sid, 100) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def set_meta(sid: str, **kw) -> dict:
    with _lock:
        p = INBOX / sid / "meta.json"
        m = json.loads(p.read_text()); m.update(kw)
        p.write_text(json.dumps(m, indent=1))
    return m


def next_queued() -> str | None:
    metas = [json.loads(p.read_text()) for p in INBOX.glob("*/meta.json")] if INBOX.exists() else []
    q = sorted((m for m in metas if m["status"] == "queued"), key=lambda m: m["submitted"])
    return q[0]["id"] if q else None


def all_metas() -> list:
    return sorted((json.loads(p.read_text()) for p in INBOX.glob("*/meta.json")), key=lambda m: -m["submitted"]) if INBOX.exists() else []


def leaderboard() -> list:
    return json.loads(LEADERBOARD.read_text()) if LEADERBOARD.exists() else []


def add_leaderboard(entry: dict):
    with _lock:
        lb = [e for e in leaderboard() if e["id"] != entry["id"]] + [entry]
        LEADERBOARD.write_text(json.dumps(lb, indent=1))

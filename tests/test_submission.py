import io, json, threading, zipfile
from http.server import ThreadingHTTPServer
import pytest
from framework.submission import policy, store, server, client, worker

GOOD = """
import torch
class KVCompressor:
    def __init__(self, model, tokenizer): pass
    def compress(self, kv, queries, info): return kv
    def decompress(self, c): return c
"""


@pytest.mark.parametrize("src,frag", [
    ("import os\n" + GOOD, "import 'os'"),
    ("import subprocess\n" + GOOD, "subprocess"),
    (GOOD + "\nx = open('/etc/passwd')\n", "'open'"),
    (GOOD + "\nexec('1')\n", "'exec'"),
    ("class A: pass\n", "no top-level class"),
    ("class KVCompressor:\n  def __init__(self, m, t): pass\n", "compress missing"),
    ("def (:\n", "syntax"),
])
def test_policy_rejects(src, frag):
    assert any(frag in e for e in policy.check_source(src)), policy.check_source(src)


def test_policy_accepts_good():
    assert policy.check_source(GOOD) == []


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "BASE", tmp_path)
    monkeypatch.setattr(store, "INBOX", tmp_path / "inbox")
    monkeypatch.setattr(store, "LEADERBOARD", tmp_path / "lb.json")
    monkeypatch.setattr(store, "TOKENS", tmp_path / "tokens.json")
    (tmp_path / "tokens.json").write_text(json.dumps({"tok-alice": "alice"}))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


def test_upload_flow(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    assert client.submit(url, "bad-token", "m", f)["http"] == 401
    bad = tmp / "bad.py"; bad.write_text("import os\n" + GOOD)
    r = client.submit(url, "tok-alice", "m", bad)
    assert r["http"] == 400 and "not allowed" in r["error"]
    r = client.submit(url, "tok-alice", "my method!", f)
    assert r["status"] == "queued" and r["member"] == "alice"
    assert (store.INBOX / r["id"] / "compress.py").exists()
    assert client.status(url, r["id"])["status"] == "queued"
    assert store.next_queued() == r["id"]


def test_zip_rejects_extra_and_traversal(env):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("compress.py", GOOD); z.writestr("../evil.py", "x")
    with pytest.raises(ValueError):
        store.add_submission("alice", "m", buf.getvalue())


def test_worker_pipeline_with_fake_runner(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    sid = client.submit(url, "tok-alice", "m", f)["id"]
    res = tmp / "experiments_res"; res.mkdir()

    def fake_runner(cmd, timeout, log):
        if "real_runner" in " ".join(cmd):
            d = worker.ROOT / "experiments" / "results" / "FAKE"
            log.write_text(str(d) + "\n")
        else:
            log.write_text("ok")
        return 0
    worker.summarize = lambda d: dict(method="m", dir="x", n=3, n_fail=0, cr=4.0, perf=97.0, eligible=True)
    out = worker.process_one(sid, runner=fake_runner)
    assert out["status"] == "done" and "CR=4.00" in out["note"]
    assert store.leaderboard()[0]["member"] == "alice"
    assert "alice" in server._page()


def test_worker_marks_failed_smoke(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    sid = client.submit(url, "tok-alice", "m", f)["id"]
    out = worker.process_one(sid, runner=lambda c, t, log: (log.write_text("x"), 1)[1])
    assert out["status"] == "failed" and "smoke" in out["note"]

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
    monkeypatch.setattr(server, "_hits", server.defaultdict(server.deque))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


def test_upload_flow(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    bad = tmp / "bad.py"; bad.write_text("import os\n" + GOOD)
    r = client.submit(url, "m", bad, author="alice")
    assert r["http"] == 400 and "not allowed" in r["error"]
    r = client.submit(url, "my method!", f, author="alice")
    assert r["status"] == "queued" and r["member"] == "alice"
    assert (store.INBOX / r["id"] / "compress.py").exists()
    assert client.status(url, r["id"])["status"] == "queued"
    assert store.next_queued() == r["id"]


def test_browser_multipart_upload_and_rate_limit(env, monkeypatch):
    import urllib.request, urllib.error
    url, tmp = env
    boundary = "XBOUNDARY"
    def body(src):
        parts = [("name", None, b"web method"), ("author", None, b"bob"), ("compress", "compress.py", src.encode())]
        out = b""
        for n, fn, data in parts:
            out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{n}\"" .encode()
            out += (f"; filename=\"{fn}\"".encode() if fn else b"") + b"\r\n\r\n" + data + b"\r\n"
        return out + f"--{boundary}--\r\n".encode()
    def post(src):
        req = urllib.request.Request(url + "/api/upload", data=body(src), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            return json.load(urllib.request.urlopen(req)), 200
        except urllib.error.HTTPError as e:
            return json.loads(e.read()), e.code
    r, code = post(GOOD)
    assert code == 200 and r["member"] == "bob" and r["name"] == "web method"
    assert "upload" in urllib.request.urlopen(url + "/").read().decode().lower()
    r, code = post("import os\n" + GOOD)
    assert code == 400
    monkeypatch.setattr(server, "RATE_LIMIT", 2)
    codes = [post(GOOD)[1] for _ in range(3)]
    assert 429 in codes


def test_zip_rejects_extra_and_traversal(env):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("compress.py", GOOD); z.writestr("../evil.py", "x")
    with pytest.raises(ValueError):
        store.add_submission("alice", "m", buf.getvalue())


def test_worker_pipeline_with_fake_runner(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    sid = client.submit(url, "m", f, author="alice")["id"]
    res = tmp / "experiments_res"; res.mkdir()

    def fake_runner(cmd, timeout, log):
        if "real_runner" in " ".join(cmd):
            d = worker.ROOT / "experiments" / "results" / "FAKE"
            log.write_text(str(d) + "\n")
        else:
            log.write_text("ok")
        return 0
    from framework.submission.benchmark_config import bench_key
    worker.summarize = lambda d: dict(method="m", dir="x", n=3, n_fail=0, cr=4.0, perf=97.0, eligible=True, bench=bench_key())
    out = worker.process_one(sid, runner=fake_runner)
    assert out["status"] == "done" and "CR=4.00" in out["note"]
    assert store.leaderboard()[0]["member"] == "alice"
    assert "alice" in server._page()


def test_worker_marks_failed_smoke(env):
    url, tmp = env
    f = tmp / "compress.py"; f.write_text(GOOD)
    sid = client.submit(url, "m", f, author="alice")["id"]
    out = worker.process_one(sid, runner=lambda c, t, log: (log.write_text("x"), 1)[1])
    assert out["status"] == "failed" and "smoke" in out["note"]


def test_host_results_ranked_with_uploads_and_other_bench_separated(env):
    from framework.submission.benchmark_config import bench_key
    mk = lambda i, m, cr, perf, bench: dict(id=i, member=m, name=i, method=i, cr=cr, perf=perf, eligible=perf >= 95, n=13, bench=bench)
    store.add_leaderboard(mk("host-kivi_b4", "host", 3.17, 99.0, bench_key()))
    store.add_leaderboard(mk("alice-x", "alice", 5.5, 96.0, bench_key()))
    store.add_leaderboard(mk("bob-y", "bob", 9.0, 80.0, bench_key()))
    store.add_leaderboard(mk("old-z", "carol", 20.0, 99.0, "files-calibration"))
    page = server._page()
    assert page.index("alice-x") < page.index("host-kivi_b4")           # ranked by CR among eligible
    assert page.index("bob-y") > page.index("host-kivi_b4")             # not eligible below
    assert "NOT comparable" in page and page.index("old-z") > page.index("NOT comparable")

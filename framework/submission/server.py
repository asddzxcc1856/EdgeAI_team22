"""Public upload page (NO account / password). Anyone who can reach the port may submit.

  python -m framework.submission.server --port 8765
  GET  /                   upload form + leaderboard (HTML)
  POST /api/upload         multipart form: name, author, compress (file), assets (optional file)
  POST /api/submit         raw zip body (compress.py [+ assets.pt]); headers X-Name, X-Author  (for client.py)
  GET  /api/leaderboard | /api/status/<id>
Safety (since uploads are executed code): policy lint -> per-IP rate limit -> bounded queue -> the worker runs
compress/decompress ONLY inside a bubblewrap sandbox (no network, no home/datasets/GPU/model). See docs.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import threading
import time
import zipfile
from collections import defaultdict, deque
from email import policy as _epolicy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from framework.benchmark.ranking import rank
from framework.submission import store

MAX_BODY = 130 * 1024 * 1024
RATE_LIMIT, RATE_WINDOW = 6, 3600          # submissions per IP per hour
MAX_QUEUED = 30
_hits = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_ok(ip: str) -> bool:
    now = time.time()
    with _hits_lock:
        q = _hits[ip]
        while q and now - q[0] > RATE_WINDOW:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return False
        q.append(now)
        return True


def parse_multipart(ctype: str, body: bytes) -> dict:
    msg = BytesParser(policy=_epolicy.default).parsebytes(
        b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    out = {}
    for part in msg.iter_parts():
        out[part.get_param("name", header="content-disposition")] = part.get_payload(decode=True) or b""
    return out


FORM = """<h2>Upload a method</h2>
<form id=f><p>Method name: <input name=name required maxlength=40> &nbsp; Your name: <input name=author maxlength=20></p>
<p>compress.py (required): <input type=file name=compress accept=.py required></p>
<p>assets.pt (optional, &le;100 MiB): <input type=file name=assets></p>
<p><button>Upload</button> <span id=msg></span></p></form>
<script>
const f=document.getElementById('f'),msg=document.getElementById('msg');
f.onsubmit=async e=>{e.preventDefault();msg.textContent='uploading...';
 const fd=new FormData(f); if(!fd.get('assets').size) fd.delete('assets');
 const r=await fetch('/api/upload',{method:'POST',body:fd}); const j=await r.json();
 if(!r.ok){msg.textContent='rejected: '+j.error;return}
 msg.textContent='queued, id='+j.id+' (status refreshes below)';
 const poll=async()=>{const s=await (await fetch('/api/status/'+j.id)).json();msg.textContent=s.id+' : '+s.status+' '+(s.note||'');
   if(s.status=='queued'||s.status=='running') setTimeout(poll,5000); else setTimeout(()=>location.reload(),1500)}; poll()};
</script>"""


def _page():
    from framework.submission.benchmark_config import bench_key
    lb = store.leaderboard()
    cur = bench_key()
    row = lambda i, e: (f"<tr><td>{i}</td><td>{html.escape(e['member'])}</td><td>{html.escape(e['name'])}</td>"
                        f"<td>{e['cr']:.2f}</td><td>{e['perf']:.1f}</td><td>{e.get('attn_rel', float('nan')):.3g}</td>"
                        f"<td>{e.get('e2e_max', float('nan')):.1f}</td><td>{e.get('n', '')}</td></tr>")
    head = "<tr><th>#</th><th>by</th><th>method</th><th>CR</th><th>Performance</th><th>attn rel err</th><th>max e2e s</th><th>n</th></tr>"

    def block(entries):
        el, non = rank(entries)
        return (f"<h4>Eligible (Performance &ge; 95), ranked by compression ratio</h4><table>{head}{''.join(row(i, e) for i, e in enumerate(el, 1))}</table>"
                f"<h4>Not eligible</h4><table>{head}{''.join(row('-', e) for e in non)}</table>")
    mine = [e for e in lb if e.get("bench") == cur]
    other = {}
    for e in lb:
        if e.get("bench") != cur:
            other.setdefault(e.get("bench", "?"), []).append(e)
    older = "".join(f"<details><summary>other benchmark: {html.escape(b)} ({len(v)} entries, NOT comparable)</summary>{block(v)}</details>"
                    for b, v in other.items())
    recent = "".join(f"<tr><td>{html.escape(m['id'])}</td><td>{m['status']}</td><td>{html.escape(m.get('note', ''))}</td></tr>"
                     for m in store.all_metas()[:30])
    form = FORM
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=20>
<title>KV compression leaderboard</title><style>body{{font:14px sans-serif;margin:2em}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse;margin-bottom:1em}}</style>
<h1>KV cache compression &mdash; test server</h1><p>Uploaded code runs in a sandbox (no network, no access to data). Results are <b>LOCAL</b>, on real Qwen3-8B KV; not official.
Everyone (host and uploads) is ranked on the <b>same</b> benchmark: <code>{html.escape(cur)}</code>.</p>
{form}<h2>Leaderboard &mdash; {html.escape(cur)}</h2>{block(mine)}{older}
<h3>Recent submissions</h3><table><tr><th>id</th><th>status</th><th>note</th></tr>{recent}</table>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            return self._send(200, _page(), "text/html")
        if self.path == "/api/leaderboard":
            return self._send(200, json.dumps(store.leaderboard()))
        if self.path.startswith("/api/status/"):
            m = store.get_meta(self.path.rsplit("/", 1)[1])
            return self._send(200 if m else 404, json.dumps(m or {"error": "unknown id"}))
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path not in ("/api/upload", "/api/submit"):
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, json.dumps({"error": "body missing or too large"}))
        ip = self.client_address[0]
        if sum(1 for m in store.all_metas() if m["status"] == "queued") >= MAX_QUEUED:
            return self._send(503, json.dumps({"error": "queue is full, try later"}))
        if not rate_ok(ip):
            return self._send(429, json.dumps({"error": f"rate limit: {RATE_LIMIT} uploads per hour"}))
        body = self.rfile.read(n)
        try:
            if self.path == "/api/upload":
                f = parse_multipart(self.headers.get("Content-Type", ""), body)
                if "compress" not in f:
                    raise ValueError("missing compress file")
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    z.writestr("compress.py", f["compress"])
                    if f.get("assets"):
                        z.writestr("assets.pt", f["assets"])
                name = f.get("name", b"unnamed").decode("utf-8", "replace")
                author = f.get("author", b"").decode("utf-8", "replace") or "anonymous"
                body = buf.getvalue()
            else:
                name, author = self.headers.get("X-Name", "unnamed"), self.headers.get("X-Author", "anonymous")
            meta = store.add_submission(author[:20], name[:40], body)
        except ValueError as e:
            return self._send(400, json.dumps({"error": str(e)}))
        self._send(200, json.dumps(meta))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    store.INBOX.mkdir(parents=True, exist_ok=True)
    print(f"serving on {a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()

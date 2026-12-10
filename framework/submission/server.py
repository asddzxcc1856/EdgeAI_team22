"""Upload server (stdlib only). Teammates POST a zip (compress.py [+ assets.pt]) with their token.

  python -m framework.submission.server --port 8765          # run on the host machine
  GET  /               leaderboard + recent submissions (HTML)
  GET  /api/leaderboard  JSON       GET /api/status/<id>  JSON
  POST /api/submit     headers: X-Token, X-Name; body = zip bytes
Run the worker separately: python -m framework.submission.worker
"""
from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from framework.benchmark.ranking import rank
from framework.submission import store

MAX_BODY = 130 * 1024 * 1024


def _page():
    lb = store.leaderboard()
    el, non = rank(lb)
    row = lambda i, e: (f"<tr><td>{i}</td><td>{html.escape(e['member'])}</td><td>{html.escape(e['name'])}</td>"
                        f"<td>{e['cr']:.2f}</td><td>{e['perf']:.1f}</td><td>{e.get('attn_rel', float('nan')):.3g}</td>"
                        f"<td>{e.get('e2e_max', float('nan')):.1f}</td><td>{html.escape(e['id'])}</td></tr>")
    head = "<tr><th>#</th><th>member</th><th>name</th><th>CR</th><th>Performance</th><th>attn rel err</th><th>max e2e s</th><th>id</th></tr>"
    recent = "".join(f"<tr><td>{html.escape(m['id'])}</td><td>{m['status']}</td><td>{html.escape(m.get('note', ''))}</td></tr>"
                     for m in store.all_metas()[:30])
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=20>
<title>KV compression leaderboard</title><style>body{{font:14px sans-serif;margin:2em}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse;margin-bottom:2em}}</style>
<h2>Leaderboard (LOCAL results on real Qwen3-8B KV &mdash; not official)</h2>
<h3>Eligible (Performance &ge; 95), by compression ratio</h3><table>{head}{''.join(row(i, e) for i, e in enumerate(el, 1))}</table>
<h3>Not eligible</h3><table>{head}{''.join(row('-', e) for e in non)}</table>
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
        if self.path != "/api/submit":
            return self._send(404, json.dumps({"error": "not found"}))
        member = store.load_tokens().get(self.headers.get("X-Token", ""))
        if not member:
            return self._send(401, json.dumps({"error": "invalid token"}))
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, json.dumps({"error": "body missing or too large"}))
        body = self.rfile.read(n)
        try:
            meta = store.add_submission(member, self.headers.get("X-Name", "unnamed"), body)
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

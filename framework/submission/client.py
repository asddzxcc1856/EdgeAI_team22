"""Teammate-side uploader (stdlib only).

  python -m framework.submission.client --server http://HOST:8765 --author you --name my_method \
      --compress path/to/compress.py [--assets path/to/assets.pt]
  python -m framework.submission.client --server http://HOST:8765 --status <id>
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.error
import urllib.request
import zipfile


def submit(server, name, compress, assets=None, author="anonymous", token=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(compress, "compress.py")
        if assets:
            z.write(assets, "assets.pt")
    req = urllib.request.Request(server.rstrip("/") + "/api/submit", data=buf.getvalue(), method="POST",
                                 headers={"X-Author": author, "X-Name": name, "Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": json.loads(e.read().decode() or "{}").get("error", str(e)), "http": e.code}


def status(server, sid):
    with urllib.request.urlopen(server.rstrip("/") + f"/api/status/{sid}") as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--author", default="anonymous")
    ap.add_argument("--name", default="unnamed")
    ap.add_argument("--compress")
    ap.add_argument("--assets")
    ap.add_argument("--status")
    a = ap.parse_args()
    print(json.dumps(status(a.server, a.status) if a.status else submit(a.server, a.name, a.compress, a.assets, a.author), indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# usage: scripts/start_server.sh [port]      (default 8765)
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m framework.submission.server --port "${1:-8765}"

#!/usr/bin/env bash
# usage: scripts/compare_results.sh [files-or-dir ...]   (default: leaderboard/local_*.json)
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m framework.benchmark.compare "$@"

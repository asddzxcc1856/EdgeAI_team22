#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m framework.benchmark.export_summaries "$@"

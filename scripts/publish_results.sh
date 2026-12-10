#!/usr/bin/env bash
# usage: scripts/publish_results.sh --member host --glob 'experiments/results/*ruler4k-*'
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m framework.submission.publish_results "$@"

#!/usr/bin/env bash
# usage: scripts/test_method.sh path/to/compress.py [--name NAME] [--author YOU] [--quick] [--max-gpu-gib N] [--isolate]
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. .venv/bin/python -m framework.local_test "$@"

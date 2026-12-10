#!/usr/bin/env bash
# usage: scripts/start_worker.sh [max_gpu_gib]   (default 8). Do not run while another Qwen3-8B evaluation holds the GPU.
cd "$(dirname "$0")/.." || exit 1
exec env -u PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
  .venv/bin/python -m framework.submission.worker --max-gpu-gib "${1:-8}"

#!/usr/bin/env bash
# One-time setup on YOUR machine. Needs: Linux/macOS, `uv` (https://docs.astral.sh/uv/), ~20 GB disk, internet.
# GPU (recommended): NVIDIA driver supporting CUDA 12.8. Use --cpu for a CPU-only torch (very slow for the 8B model).
set -e
cd "$(dirname "$0")/.."
uv venv .venv --python 3.13
if [ "$1" = "--cpu" ]; then
  uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
else
  uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
fi
uv pip install --python .venv/bin/python transformers accelerate pyarrow pandas pytest huggingface_hub
env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m framework.data_loader.download --model
echo "setup done. Next: scripts/test_method.sh path/to/compress.py"

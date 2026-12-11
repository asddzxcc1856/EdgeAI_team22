#!/usr/bin/env bash
# Recreate the hackathon evaluation environment (versions from hack.pdf section 2.2)
# and download the models. Run from WSL: bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"

uv venv --python 3.13.5 .venv
uv pip install --python .venv/bin/python "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-eval.txt

.venv/bin/python - <<'EOF'
import sys
import torch, triton, transformers, tokenizers, safetensors, accelerate, huggingface_hub, numpy
print("python", sys.version.split()[0])
for m in (torch, triton, transformers, tokenizers, safetensors, accelerate, huggingface_hub, numpy):
    print(f"{m.__name__:16s} {m.__version__}")
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF

if [[ "${SKIP_MODELS:-0}" != "1" ]]; then
    .venv/bin/hf download Qwen/Qwen3-4B
    .venv/bin/hf download Qwen/Qwen3-8B
fi

#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/logs/%x_%j.log
# usage: sbatch -w NODE --gres=gpu:1 -J name harness/run.sbatch <kvbench args...>
cd /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name --format=csv,noheader)"; date
timeout 7000 .venv/bin/python harness/kvbench.py "$@"
echo "EXIT $?"; date

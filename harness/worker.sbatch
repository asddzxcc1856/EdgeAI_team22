#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/logs/%x_%j.log
# usage: sbatch -w NODE --gres=gpu:1 -J wNAME harness/worker.sbatch NAME [QWEN_PATH]
cd /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ -n "$2" ] && export QWEN_PATH="$2"
echo "host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"; date
.venv/bin/python harness/worker.py "$1" 14400
echo "EXIT $?"; date

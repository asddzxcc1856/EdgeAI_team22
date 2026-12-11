#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH -o /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/logs/%x_%j.log
# usage: sbatch -w NODE --gres=gpu:1 -J NAME tools/run_py.sbatch script.py args...
cd /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"; date
.venv/bin/python "$@"
echo "EXIT $?"; date

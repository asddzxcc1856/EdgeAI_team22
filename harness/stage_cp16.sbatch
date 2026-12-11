#!/bin/bash
#SBATCH -w cp16
#SBATCH -c 4
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --job-name=stage_model
#SBATCH -o /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/logs/stage_cp16_%j.log
set -e
D=/var/tmp/mctsai/EdgeAI_teman22
mkdir -p $D/models
date; rsync -a --info=progress2 /mnt/bapve/thome/mctsai/edge_ai/hackathon/EdgeAI_team22/models/Qwen3-8B $D/models/ ; date
du -sh $D/models/Qwen3-8B

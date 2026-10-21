#!/bin/bash
# The benchmark on one CARC GPU, same flags as python -m harness. Results cache under results/, so a job that runs
# out of time resumes where it stopped when resubmitted. One encoder per job, about 2-2.5 h each on an A40:
#   sbatch harness/harness.sbatch --models hingbert wordtfidf chartfidf
#   sbatch harness/harness.sbatch --models hingroberta
#   sbatch harness/harness.sbatch --models mmbert
#   sbatch harness/harness.sbatch --models hingmmbert
# Parallel jobs must find results/treated/ already built (they would race to write it): carc/sync.sh push sends
# it, built locally, along with the datasets. Compute nodes have no internet, so once, on a login node:
#   UV_CACHE_DIR=$HOME/.cache/uv uv sync
#   uv run python -c "from transformers import AutoModel, AutoTokenizer; from models import HUB; [(AutoTokenizer.from_pretrained(i), AutoModel.from_pretrained(i)) for i in HUB.values()]"
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --constraint=a40|a100|l40s
#SBATCH --time=04:00:00
#SBATCH --job-name=orthobench
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
uv run --no-sync python -m harness "$@"

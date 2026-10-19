#!/bin/bash
# The benchmark on one CARC GPU, same flags as python -m harness. Results cache under results/, so rerunning is free.
#   sbatch harness/harness.sbatch                        everything: roughly 2 h on an A40 at 3 seeds
#   sbatch harness/harness.sbatch --models hingmmbert    one model per job, four jobs in parallel
# Env: $HOME/venvs/hing2 from models/hingmmbert/build_env.sh. Compute nodes have no internet, so once, on a login node:
#   python data/_raw.py
#   python -c "from transformers import AutoModel, AutoTokenizer; from models import HUB; [(AutoTokenizer.from_pretrained(i), AutoModel.from_pretrained(i)) for i in HUB.values()]"
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --constraint=a40|a100
#SBATCH --time=06:00:00
#SBATCH --job-name=orthobench
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
"$HOME/venvs/hing2/bin/python" -m harness "$@"

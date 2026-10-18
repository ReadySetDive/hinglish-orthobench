#!/bin/bash
# HingmmBERT pretraining SWEEP trial (docs/hingmmbert-pretrain-hparams.md; NOTES.md 2026-10-15).
# WSD schedule: 20M-token warmup (same as the 2B run's), constant LR to 100M tokens, the full trainer state
# at 100M kept as <run>/stable-100M (the 2B run can continue the winner from there with --init-from), then a
# 1-sqrt decay over 20M tokens to tok-120M. Per-tweet attention (--doc-mask). Held-out MLM loss at a fixed
# 15% mask (HingCorpus's own validation file) for stable-100M and tok-120M goes to <run>/eval.json.
#
# The job name is the run name; trial settings come as arguments. Step 1, the LR sweep at 15% masking:
#   sbatch --job-name=sweep-lr5e-5   models/hingmmbert/pretrain.sbatch --lr 5e-5
#   sbatch --job-name=sweep-lr1.5e-4 models/hingmmbert/pretrain.sbatch --lr 1.5e-4
#   sbatch --job-name=sweep-lr3e-4   models/hingmmbert/pretrain.sbatch --lr 3e-4
# Step 2, at the winning LR X only:
#   sbatch --job-name=sweep-lrX-d5   models/hingmmbert/pretrain.sbatch --lr X --decay-mlm-prob 0.05
# (15% stable -> 5% in the decay, as mmBERT did; rank this one on frozen_probe.py, not held-out loss)
# Winner (step 1): lowest held-out loss of tok-120M, confirmed by embeddings/frozen_probe.py (dev macro-F1).
#
# Same chunking/resume/watchdog as pretrain_pilot.sbatch: 100-min chunks, the same command resumes, a chunk
# resubmits itself only after a clean stop. Stop a chain: scancel --me --name=<run>
# Cost: 20 SU/min. 120M tokens is ~76 min on an A40 at 26.4k tokens/s (per-tweet attention may be slower),
# so usually one chunk: ~1.5-2.4k SU per trial.
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a40|a100
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=sweep
#SBATCH --dependency=singleton
#SBATCH --output=embeddings/carc/logs/%x_%j.out
set -euo pipefail

export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
RUN=$SLURM_JOB_NAME
export KEEP_DIR=$HOME/hingmmbert                          # $KEEP_DIR/$RUN/{stable-100M,tok-120M,eval.json}
export CKPT_ROOT=$HOME/hingmmbert-ckpt/$RUN               # resumable trainer state, shared by all chunks
MODEL=$HOME/models/mmBERT-base
CORPUS=$HOME/data/L3Cube-HingCorpus_roman.tar.gz

PY=$HOME/venvs/hing2/bin/python
LOG=embeddings/carc/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
[ "$RUN" != "sweep" ] || { echo "give each trial its own --job-name (it is the run name)"; exit 1; }
[ -x "$PY" ] || { echo "no venv at $PY"; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "no model at $MODEL"; exit 1; }
[ -f "$CORPUS" ] || { echo "no corpus at $CORPUS"; exit 1; }
[ -f "$KEEP_DIR/$RUN/DONE" ] && { echo "$RUN already finished ($KEEP_DIR/$RUN/DONE)"; exit 0; }

mkdir -p "$KEEP_DIR/$RUN"
echo "$SLURM_JOB_ID $(date +%FT%T) $(hostname) $*" >> "$KEEP_DIR/$RUN/chunks.txt"
echo "$(date)  chunk $(wc -l < "$KEEP_DIR/$RUN/chunks.txt") on $(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader)  args: $*"
"$PY" models/hingmmbert/pretrain.py --model "$MODEL" --corpus "$CORPUS" --run "$RUN" \
    --schedule wsd --warmup-tokens 20M --stable-tokens 100M --decay-tokens 20M --doc-mask \
    --stop-after-minutes 100 "$@" &
pid=$!

# startup watchdog (see pretrain_pilot.sbatch): no training step logged within 15 min -> cancel
for _ in $(seq 90); do
    grep -q '{"step"' "$LOG" && break
    kill -0 $pid 2>/dev/null || break
    sleep 10
done
if ! grep -q '{"step"' "$LOG" && kill -0 $pid 2>/dev/null; then
    echo "$(date)  no training progress in 15 min, cancelling (hung on startup?)"
    scancel "$SLURM_JOB_ID"
fi
if wait $pid; then status=0; else status=$?; fi
echo "$(date)  python exited with status $status"
ls -la "$KEEP_DIR/$RUN"/
[ -f "$KEEP_DIR/$RUN/eval.json" ] && cat "$KEEP_DIR/$RUN/eval.json"

MAX_CHUNKS=${MAX_CHUNKS:-4}
if [ "$status" -eq 0 ] && [ ! -f "$KEEP_DIR/$RUN/DONE" ]; then
    if [ "$(wc -l < "$KEEP_DIR/$RUN/chunks.txt")" -lt "$MAX_CHUNKS" ]; then
        read -r limit feat < <(squeue -h -j "$SLURM_JOB_ID" -o "%l %f")
        sbatch --job-name="$SLURM_JOB_NAME" --time="$limit" --constraint="$feat" \
            models/hingmmbert/pretrain.sbatch "$@"
    else
        echo "$MAX_CHUNKS chunks used and still not done; not resubmitting"
    fi
fi
exit "$status"

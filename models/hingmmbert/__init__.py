"""Hing-mmBERT: jhu-clsp/mmBERT-base with 2B tokens of continued masked-LM pretraining on L3Cube-HingCorpus. @matt.

Everything needed to reproduce the exact checkpoint is in this folder:

  pretrain.py             the trainer (held-out MLM loss included: pretrain.py --eval-only <model dir>)
  pretrain.sbatch         the CARC job it ran under (chunked, resumable, self-resubmitting)
  build_env.sh            builds the Python env from requirements-lock.txt, plain venv + pip, no uv
  requirements-lock.txt   the exact package versions used

Inputs, both under $HOME on CARC:
  $HOME/models/mmBERT-base                      jhu-clsp/mmBERT-base, snapshot from the Hugging Face Hub
  $HOME/data/L3Cube-HingCorpus_roman.tar.gz     https://github.com/l3cube-pune/code-mixed-nlp (Google Drive link
                                                in that README). CC BY-NC-SA 4.0: derived weights carry the same
                                                license. Read streamed from the archive, never extracted,
                                                unfiltered, exactly as HingBERT saw it.

The recipe, two jobs. Warmup-stable-decay schedule, lr 3e-4, 15% masking throughout, 64 sequences x 512 tokens
per step, per-tweet attention (--doc-mask), seed 544, bf16.

  1. a 120M-token trial that leaves its stable-phase state at 100M tokens as sweep-lr3e-4/stable-100M:
       sbatch --job-name=sweep-lr3e-4 models/hingmmbert/pretrain.sbatch --lr 3e-4 --micro-batch 32
     (it ran alongside --lr 5e-5 and --lr 1.5e-4; 3e-4 won on held-out loss, 2.346 at 120M tokens)

  2. continue that state at the same constant lr to 1.8B tokens, then a 1-sqrt decay over 200M to 2.0B:
       MAX_CHUNKS=16 sbatch --job-name=hingmmbert-2b --time=20:00:00 \\
           models/hingmmbert/pretrain.sbatch --lr 3e-4 --micro-batch 32 \\
           --init-from $HOME/hingmmbert/sweep-lr3e-4/stable-100M --stable-tokens 1.8B --decay-tokens 200M \\
           --stop-after-minutes 1140
     Output: $HOME/hingmmbert/hingmmbert-2b/{stable-1800M,tok-2000M,eval.json}. The model is tok-2000M.
     About 11 h on one L40S at 44.6k tokens/s (A100: 28k, A40: 27.7k), 22 GB of GPU memory.

Held-out MLM loss (20k lines of HingCorpus's validation file, fixed 15% mask, per-tweet attention), for
reference: mmBERT-base 4.648; our earlier 1B-token run at lr 5e-5, 2.351; this run at 1.8B before the decay,
2.078; the final tok-2000M, 1.972.
"""

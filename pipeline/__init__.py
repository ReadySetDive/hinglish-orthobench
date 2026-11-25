"""From SentiMix and the SM80 rafts to every table and figure of the swap experiments (H1, H2, H3, H5), one module per
step, run from the repository root in this order. Everything is written under results/pipeline/.
Every input downloads itself on first use: SentiMix and the 3,155 SM80 rafts (data/raw/sm80/rafts.json, from the public
dataset hinglish-orthobench/sm80-rafts) into data/raw/, and the four base models from the Hugging Face Hub, HingMBERT 1B
(hinglish-orthobench/hing-mmbert-1b) and 2B (hinglish-orthobench/hing-mmbert) among them.
What the steps write is also in the team's private dataset hinglish-orthobench/sentimix-swaps, so a run can start part
way (team members: ask Matt to add you to the hinglish-orthobench organisation on Hugging Face). From the repository
root, for example the dev swap list and train sets of steps 1 and 2:
  hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "results/pipeline/dev/*" "results/pipeline/train/*" --local-dir .
  gunzip results/pipeline/dev/swaps.jsonl.gz

1. uv run python -m pipeline.swaps                              the dev swap list                                   CPU
2. uv run python -m pipeline.denorm_train SEED                  the two denormalized train sets, SEED 1 to 5        CPU
3. uv run python -m pipeline.finetune MODEL TRAINING SEED       4 encoders x 3 training treatments x 5 seeds        GPU
4. uv run python -m pipeline.tfidf                              the two TF-IDF baselines, fitted and scored         CPU
5. uv run python -m pipeline.score MODEL TRAINING SEED          each fine-tuned encoder, scored                     GPU
6. uv run python -m pipeline.layer_cosine                       H5's layer cosines, 3 encoders x 3 seeds            GPU
7. uv run python -m pipeline.tables                             the measures, the H1, H2, H3 tables and H5's        CPU
                                                                loads only logs not yet in pipeline.duckdb; delete it and its .wal to rebuild from nothing
8. uv run python -m pipeline.figures                            the H1, H2 and H5 figures                           CPU

uv run python -m pipeline     prints this order.
"""

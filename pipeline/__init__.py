"""From SentiMix and the SM80 rafts to every table and figure of the swap experiments (H1, H2, H3, H5), one module per
step, run from the repository root in this order. Everything is written under results/pipeline/.
Two inputs are not built here; both come from the team's Hugging Face dataset hinglish-orthobench/sentimix-swaps:
data/raw/sm80/rafts.json (the 3,155 SM80 rafts) and models/weights/hingmbert-1b (the HingMBERT 1B checkpoint, for
pipeline.finetune only). From the repository root, for example:
  hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "data/raw/sm80/*" "results/pipeline/dev/*" "results/pipeline/train/*" --local-dir .

1. uv run python -m pipeline.swaps                              the dev swap list                                   CPU
2. uv run python -m pipeline.denorm_train SEED                  the two denormalized train sets, SEED 1 to 5        CPU
3. uv run python -m pipeline.finetune MODEL TRAINING SEED       4 encoders x 3 training treatments x 5 seeds        GPU
4. uv run python -m pipeline.tfidf                              the two TF-IDF baselines, fitted and scored         CPU
5. uv run python -m pipeline.score MODEL TRAINING SEED          each fine-tuned encoder, scored                     GPU
6. uv run python -m pipeline.layer_cosine                       H5's layer cosines, 3 encoders x 3 seeds            GPU
7. uv run python -m pipeline.tables                             the measures, the H1, H2, H3 tables and H5's        CPU
                                                                loads only logs not yet in pipeline.duckdb; delete it to rebuild from nothing
8. uv run python -m pipeline.figures                            the H1, H2 and H5 figures                           CPU

uv run python -m pipeline     prints this order.
"""

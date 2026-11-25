# Handoff

This note describes the project as of November 10, 2026. The current method and results are in `docs/METHODS.md` and
`docs/plan.html`.

Where the project stands, following `docs/research-plan.drawio`. The green boxes are done or under way; this covers
those first. One point = 0.01 macro-F1. All model selection used the dev set.

## Done

### Training recipe and models

Five models: word TF-IDF, character TF-IDF, mmBERT-base, HingMBERT (ours) and HingRoBERTa. HingBERT was dropped.
(Since then, November 2026: the pipeline uses six: word TF-IDF, character TF-IDF, mmBERT-base, HingMBERT 1B,
HingMBERT 2B (ours) and HingRoBERTa.)
`python -m harness` trains and scores them; results land in `results/runs/`.

### Cleaning the training data with confident learning

`python -m harness.clean --model <model> --seeds 3` flags train tweets whose label is probably wrong, retrains without
them, and repeats until dev stops improving.

| Model | Dev macro-F1, original train | Dev macro-F1, cleaned | Rounds kept | Train tweets dropped |
|---|---|---|---|---|
| HingMBERT (ours) | 0.674 | 0.684 | 2 | 4,404 |
| HingRoBERTa | 0.679 | 0.683 | 2 | 3,951 |
| mmBERT-base | 0.639 | 0.651 | 1 | 4,261 |

Means of 3 seeds. The dropped tweet ids are in `results/flags/<model>/final.json`. Model weights were not saved, so
cleaned models have to be retrained from those lists.

### More natural spelling variation

Natural variants replaced 6.7% of words. To get more, we built rafts: groups of spellings of the same Hindi word
(`nahi nhi ni nahin nai nehi`), from hinglishNorm and the Dakshina romanization lexicon. Code in `rafts/`, rules and
their reasons in `rafts/rules.md`.

- 14,349 rafts. 43.7% of SentiMix's Hindi-tagged words are in one, so they have at least one other spelling to swap in.
- The rules favour clean rafts over big ones: among the 100 most frequent words, one raft holds a wrong word
  (`maa maan ma`). Some frequent words have no raft (`ko ka ye jo tha tu`).
- `python -m rafts.build` writes `results/rafts/rafts.json`. `python -m rafts.screen` writes a review page,
  `results/rafts/screen.html`, for a Hindi speaker to check the rafts and try other rules.
- (Since then, November 2026: the pipeline uses the 3,155 SM80 rafts at `data/raw/sm80/rafts.json`; how they are
  built is in `docs/raft-story.html`.)

### How much spelling varies in SentiMix already

The box "fully normalize to the most common spelling" turned into counting spellings within rafts on SentiMix train:

- 18.7% of raft words are written in a less common spelling of their word. The median tweet has 12% of its raft words
  in a less common spelling; 90% of tweets have at most 50%.
- Most words have one dominant spelling (median 82% of uses) plus a thin tail (`hai` 83% / `h` 17%).

That rate is the "actually normal" marker for the dose-response curve.

### First robustness checks (dev, one seed each)

Every raft word in dev set to its most common spelling, then to its rarest spelling that SentiMix train uses:

| Model | Most common spelling | Rarest spelling | Flip rate, rarest |
|---|---|---|---|
| HingMBERT (ours) | +0.3 points | -0.1 points | 8.6% |
| mmBERT-base | -0.2 points | -1.4 points | 11.8% |

Only the mmBERT-base drop is clearly above noise. The rule-based edits in `variants/denormalization_rule_based.py`
cover 45% of the less common spellings SentiMix writers use; not covered: short forms like `k`, `h`, `kr`, `pr`,
added n (`kyun`, `mein`) and swaps like `ph`/`f`, `w`/`v`.

### Test set

The harness scores five versions of the test set. The midterm grid (original training data) was scored on test.
The cleaned models have not been scored on test yet.

## Not done

(Since then, November 2026: the panel work is finished, and the remaining work is organized by the five hypotheses,
H1 to H5, in `docs/METHODS.md` and `docs/plan.html`.)

- Panel validation (red box).
- The dose-response sweep of natural and rule-based variants, with the normal rate marked.
- Tables of correct -> incorrect and incorrect -> correct flips per model.
- Hidden-state probing and the regression on flips.

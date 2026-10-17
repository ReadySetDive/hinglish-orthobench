# hinglish-orthobench

CSCI 544 (USC, Fall 2026) team repo: robustness of Hinglish sentiment classification to real
spelling variation. One rule for everything here: **a fresh clone plus the raw data must reproduce
every number we report, from source.** No hand-edited data, no notebook-only results.

## Layout

| Path | What | Owner |
|---|---|---|
| `variants/normalization_rule_based.py` | word -> standard spelling, hand-written rules | Vls |
| `variants/denormalization_rule_based.py` | word -> one step rarer, hand-written rules | vraj |
| `variants/normalization_natural_lang.py` | word -> standard spelling, from hinglishNorm | Samruddhi |
| `variants/denormalization_natural_lang.py` | word -> one step rarer, from hinglishNorm | Medini |
| `scripts/clean_sentimix.py`, `scripts/clean_hinglishnorm.py` | raw data -> cleaned data, with provenance | Shail |
| `data/` | raw and cleaned data, never committed; see `data/README.md` | |
| `harness/` (coming) | imports the four functions, builds perturbed test sets, fine-tunes and scores models | Matt |

## The function contract (all four files)

```python
def <name>(word: str, rng: random.Random) -> str
```

- `word` is one lowercase Latin-alphabet token the harness has already decided is a Hindi word.
  Punctuation, @mentions, #hashtags, numbers and English words never reach you.
- Return the new spelling, lowercase. **If you have nothing to do, return `word` unchanged.** Never
  return `None`; never raise on an ordinary word.
- `rng` is a `random.Random`. Every random choice goes through it (`rng.random()`, `rng.choice`),
  never the global `random` module. Normalizers may ignore it.
- **Normalizers are idempotent:** `f(f(w)) == f(w)`.
- **Denormalizers are chainable:** the harness may call `f(f(w))` for a two-step-rarer spelling, so
  each call moves one step rather than jumping to the rarest form.
- Pure function: no printing, no file writes, no global seeding. Load resources (hinglishNorm,
  lexicons) once, lazily, at module level; the call itself must be fast (about 26k calls per test set).
- Read data from `data/clean/` (Shail's outputs) or, until those exist, `data/raw/`. Resolve paths
  from `REPO = Path(__file__).resolve().parents[1]`, never from the working directory.
- Python 3.11+, standard library plus `pandas` if needed. Other dependencies: ask first.
- Helpers live in the same file. The harness touches only the one public function.
- Your docstring says what rules or data you use, what you deliberately leave alone, and one example.
  Cite what you read: the literature review is part of the job.

## Workflow

- Branch per person (for example `vls/norm-rules`), pull request into `main`, one reviewer. Small commits.
- Each function file ends with an `if __name__ == "__main__":` block that prints a few examples, so a
  reviewer can run `python variants/<file>.py` and see it work.
- Due: working first version by the Tuesday 7 PM meeting. Office hours Sunday and Monday 7 PM.

## Reproduce (target shape; harness lands this week)

1. Fetch raw data into `data/raw/` (see `data/README.md`).
2. `python scripts/clean_sentimix.py && python scripts/clean_hinglishnorm.py`
3. `python harness/build_sets.py` writes perturbed test sets using the four functions.
4. `python harness/finetune.py ...` and `python harness/score.py ...` produce the tables.

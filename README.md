# hinglish-orthobench

Robustness of Hinglish sentiment classification to real spelling variation. USC CSCI 544, Fall 2026.

## Where things are

The project measures how respelling one Hindi word in a Hinglish tweet moves sentiment classifiers, on SentiMix.

- The plan and results: `docs/plan.html`, hosted at https://huggingface.co/spaces/hinglish-orthobench/plan.
- The method in words: `docs/METHODS.md`.
- How the rafts (groups of spellings of the same Hindi word) are built: `docs/raft-story.html`; the rafts file, `data/raw/sm80/rafts.json`, downloads on first use from the team's public dataset `hinglish-orthobench/sm80-rafts`.
- How to run it: `uv run python -m pipeline` prints the eight steps in order; each is `uv run python -m pipeline.<step>`.

## Run it

Install [uv](https://docs.astral.sh/uv/), then from this folder:

```sh
uv sync                                  # makes .venv and installs the repo into it
uv run python variants/severity.py       # run any file like this
```

## Your file

| Who | File | What |
|---|---|---|
| Shail Shah | `data/loaders.py` | `load_sentimix`, `load_hinglishnorm` |
| Vaibhav Shah | `variants/normalization_rule_based.py` | rules: word -> standard spelling |
| Vraj Patel | `variants/denormalization_rule_based.py` | rules: word -> rarer spelling |
| Samruddhi Saoji | `variants/normalization_natural_lang.py` | hinglishNorm: word -> standard spelling |
| Medini Patil | `variants/denormalization_natural_lang.py` | hinglishNorm: word -> rarer spelling |
| Junlin "Charlie" Chen | `models/tfidf.py` | word and character TF-IDF + logistic regression |
| Matthew Gordy | `data/schema.py`, `data/_raw.py`, `variants/severity.py`, BERT models, harness | |

Your file's docstring says what it has to do. `variants/README.md` has the shared contract for the four variant functions.

## TF-IDF baselines

From the repository root, run `python -m models.tfidf`. The word model uses
whitespace-delimited 1-2-grams (including punctuation and emoji); the character
model uses `char_wb` 2-5-grams. Both use `min_df=2`, sublinear TF, lowercasing,
and L2 logistic regression with `max_iter=2000` and seed 544.

Each model selects C from 0.5, 1.0, and 2.0 using development macro-F1, choosing
the smaller C on ties. Vocabulary, IDF, and classifier weights are fitted only
on train. Calling `fit` without dev uses C=1.0. The training command never loads
the test split. It also reports a majority baseline selected from train.

Outputs go to the Git-ignored `results/tfidf/` directory; use `--output-dir PATH`
to choose another location:

- `scores.json`: selected parameters, candidate dev scores, macro-F1, accuracy,
  per-class F1, confusion matrices (rows=gold, columns=predicted), package versions,
  and SHA-256 hashes of the cleaned split records serialized as JSON with sorted keys.
- `wordtfidf-dev.jsonl` and `chartfidf-dev.jsonl`: aligned IDs, gold labels,
  predictions, and probabilities in `negative, neutral, positive` order.
- `wordtfidf.joblib` and `chartfidf.joblib`: complete fitted sklearn pipelines.

TF-IDF-only CPU work can use a Python 3.11+ virtual environment with
`python -m pip install numpy scikit-learn pytest`; importing these models does
not load PyTorch or transformers. The full benchmark still uses the dependencies
installed by `uv sync`. Run `python -m pytest tests/test_tfidf.py` for the baseline
tests, or `python -m pytest` for the full test suite. Unit tests use local fixtures
and do not download data.

## Data loading and cleaning

`data/_raw.py` downloads the published datasets on first use and caches them in
`data/raw/` (ignored by Git). Internet access is needed for the first run; later
runs read the local cache. Manual downloads are normally unnecessary.

Normal downstream code uses the public API:

```python
from data import load_sentimix, load_hinglishnorm

train = load_sentimix("train")
rows = load_hinglishnorm()
```

The public loaders return the existing `Tweet` and `Row` dictionary schemas,
preserving record counts, order, IDs, labels, tags, and other metadata. They
apply only conservative formatting cleanup to text: NFC Unicode normalization,
replacement of control characters with spaces, and collapsing/stripping
whitespace. SentiMix token boundaries are retained. The loaders do not correct,
translate, transliterate, or standardize spelling, remove stopwords or
punctuation, alter emojis or labels, or deduplicate records. Orthographic
variation is benchmark signal and must remain visible to downstream models.

Run a small smoke test after the first cache fill:

```sh
python -c "from data import load_sentimix, load_hinglishnorm; print(len(load_sentimix('train')), len(load_hinglishnorm()))"
```

Run the tests with `python -m pytest`. The interactive audit notebook loads both
raw and cleaned records through the repository loaders and compares them:

```sh
uv run --with jupyter jupyter notebook notebooks/01_data_cleaning_audit.ipynb
uv run --with jupyter jupyter nbconvert --to notebook --execute notebooks/01_data_cleaning_audit.ipynb --output 01_data_cleaning_audit.executed.ipynb
```

The current published split sizes are SentiMix 14,000/3,000/3,000 and
hinglishNorm 13,494 total (10,795 train and 2,699 test). The `all` hinglishNorm
file includes the same test rows as the published test split. The audit
notebook calculates data-quality findings from the cached files when executed.
In the current audit, formatting cleanup changed 33 of 20,000 SentiMix records
(0.165%) and no hinglishNorm text. SentiMix has one repeated training text and
two exact cross-split text overlaps between train and test, with no ID overlap.
hinglishNorm has 428 repeated inputs in the full file, 117 input overlaps
between train and test, and 2,046 rows where whitespace-token count differs
from tag count. Tags and source text are retained exactly apart from formatting
cleanup; these audit findings are not repaired by the loaders.

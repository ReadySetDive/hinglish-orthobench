# hinglish-orthobench

Robustness of Hinglish sentiment classification to real spelling variation. USC CSCI 544, Fall 2026.

## Run it

Install [uv](https://docs.astral.sh/uv/), then from this folder:

```sh
uv sync                                  # makes .venv and installs the repo into it
uv run python variants/severity.py       # run any file like this (stubs raise NotImplementedError until written)
```

## Your file

| Who | File | What |
|---|---|---|
| @shail | `data/loaders.py` | `load_sentimix`, `load_hinglishnorm` |
| @vaibhav | `variants/normalization_rule_based.py` | rules: word -> standard spelling |
| @vraj | `variants/denormalization_rule_based.py` | rules: word -> rarer spelling |
| @samruddhi | `variants/normalization_natural_lang.py` | hinglishNorm: word -> standard spelling |
| @medini | `variants/denormalization_natural_lang.py` | hinglishNorm: word -> rarer spelling |
| @charlie | `models/tfidf.py` | word and char TF-IDF + logistic regression |
| @matt | `data/schema.py`, `data/_raw.py`, `variants/severity.py`, BERT models, harness | |

Your file's docstring says what it has to do. `variants/README.md` has the shared contract for the four variant functions.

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
jupyter notebook notebooks/01_data_cleaning_audit.ipynb
jupyter nbconvert --to notebook --execute notebooks/01_data_cleaning_audit.ipynb --output 01_data_cleaning_audit.executed.ipynb
```

The current published split sizes are SentiMix 14,000/3,000/3,000 and
HinglishNorm 13,494 total (10,795 train and 2,699 test). The `all` HinglishNorm
file includes the same test rows as the published test split. The audit
notebook calculates data-quality findings from the cached files when executed.
In the current audit, formatting cleanup changed 33 of 20,000 SentiMix records
(0.165%) and no HinglishNorm text. SentiMix has one repeated training text and
two exact cross-split text overlaps between train and test, with no ID overlap.
HinglishNorm has 428 repeated inputs in the full file, 117 input overlaps
between train and test, and 2,046 rows where whitespace-token count differs
from tag count. Tags and source text are retained exactly apart from formatting
cleanup; these audit findings are not repaired by the loaders.

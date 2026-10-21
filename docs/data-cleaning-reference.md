# Data loading and cleaning reference

This document describes the dataset loader implementation, its guarantees, and
the findings from the data cleaning audit. It is intended as a reference for
contributors working on models, variants, and evaluation.

## Data flow

Normal downstream code should use the public API:

```python
from data import load_sentimix, load_hinglishnorm

train = load_sentimix("train")
rows = load_hinglishnorm()
```

The raw fetchers in `data/_raw.py` download upstream files on first use and
cache them in `data/raw/`. The cache is ignored by Git. Subsequent calls read
from the local cache. Internet access is therefore normally needed only on the
first load. Public loaders in `data/loaders.py` call those fetchers, clean text,
and return the original schema types. Training and evaluation code should not
read the cache files directly.

```text
Upstream dataset → raw fetcher and cache → typed raw records
    → public loader → conservative text cleanup → typed records
    → models and evaluation
```

## Record schemas and split sizes

Both schemas in `data/schema.py` are `TypedDict` definitions; at runtime their
records are ordinary dictionaries.

| Dataset | Fields |
|---|---|
| SentiMix `Tweet` | `id: str`, `label: Literal["negative", "neutral", "positive"]`, `toks: list[str]`, `tags: list[str]` |
| HinglishNorm `Row` | `id: int`, `inputText: str`, `tags: list[str]`, `normalizedText: str` |

Verified split sizes:

| Dataset | Split | Rows |
|---|---:|---:|
| SentiMix | train | 14,000 |
| SentiMix | dev | 3,000 |
| SentiMix | test | 3,000 |
| HinglishNorm | all | 13,494 |
| HinglishNorm | train | 10,795 |
| HinglishNorm | test | 2,699 |

The HinglishNorm `all` file includes the published test rows.

## Cleaning contract

The loaders apply the same small set of formatting operations to text fields:

1. Require text values to be strings; invalid values raise `TypeError`.
2. Normalize Unicode to NFC.
3. Replace Unicode control characters (category `Cc`) with spaces.
4. Collapse consecutive whitespace and strip leading/trailing whitespace.

SentiMix tokens are cleaned individually, retaining the token list and its
order. HinglishNorm input and target strings are cleaned independently; the
published target is never regenerated.

Each loader returns a new list of records and copies mutable text/tag lists.
This prevents cleanup from mutating the raw records returned by the fetcher.
The loaders preserve record count and order, IDs, labels, tags, and other
metadata. Invalid split names raise `ValueError`. Cleaning is deterministic,
idempotent, and has no plotting or file-writing side effects.

The implementation deliberately does not translate, transliterate, spell
correct, stem, lemmatize, remove stopwords, standardize Romanized Hindi, replace
emojis, reduce repeated letters, strip sentiment-bearing punctuation, normalize
hashtags or mentions, remap labels, deduplicate, rebalance, or resample. These
forms can be the signal studied by this orthographic benchmark.

The raw scan found no text requiring NFC conversion, newline/tab replacement,
or HTML entity decoding. HTML entities are not decoded by the loaders.

## Audit notebook

`notebooks/01_data_cleaning_audit.ipynb` compares raw and cleaned records. It
loads cleaned data through the public API; raw imports are used only to audit
before-and-after behavior. The notebook checks types, counts, order, IDs,
labels, tags, and metadata. It includes examples, summary tables, and charts for
label and tag distributions, text lengths, split overlaps, token/tag
alignment, and changed versus unchanged records.

Execute it from the repository root after dependencies and data are available:

```sh
jupyter notebook notebooks/01_data_cleaning_audit.ipynb
jupyter nbconvert --to notebook --execute notebooks/01_data_cleaning_audit.ipynb --output 01_data_cleaning_audit.executed.ipynb
```

The executed copy is generated output and is not checked in.

## Current audit findings

The audit of the cached published data found:

- SentiMix formatting cleanup changed 33 of 20,000 records (0.165%): 18 train,
  3 dev, and 12 test. The changes were whitespace cleanup and one control
  character replacement. HinglishNorm formatting cleanup changed 0 of 13,494
  records.
- SentiMix label totals were 7,492 neutral, 5,892 negative, and 6,616 positive.
  There were no duplicate IDs. One exact duplicate text appeared in train;
  there were no conflicting labels among duplicate-text groups. Train/test had
  two exact text overlaps and no ID overlap.
- HinglishNorm had no duplicate IDs and 428 repeated input strings in the full
  file. Train/test shared 117 exact input strings and no IDs.
- A whitespace-token-count versus tag-count check aligned on 11,448 of 13,494
  HinglishNorm rows; 2,046 rows differed. This check assumes whitespace
  tokenization. Confirm the dataset's intended tokenization before treating
  these rows as annotation errors. The loader does not alter tags to force
  alignment.
- The audit marked 185 SentiMix rows above the SentiMix character-length p99
  and 236 HinglishNorm rows above the input-token-length p99.

Duplicate and overlap findings are reported rather than repaired. In
particular, the observed train/test input overlaps should be considered when
interpreting evaluation results.

## Reproducing checks

Run the unit tests and type check:

```sh
python -m pytest -q
python -m mypy data/loaders.py data/__init__.py
```

Run a loader smoke test (the first invocation may need internet access to fill
the cache):

```sh
python -c "from data import load_sentimix, load_hinglishnorm; print(len(load_sentimix('train')), len(load_hinglishnorm()))"
```

The data cleaning unit tests use synthetic records and do not require network
access. The notebook and smoke test use the real cached dataset.

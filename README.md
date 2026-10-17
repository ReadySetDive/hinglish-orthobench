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

Everyone's code gets data through `from data import load_sentimix, load_hinglishnorm`. The datasets download themselves on first use. That works today, before `data/loaders.py` is written.

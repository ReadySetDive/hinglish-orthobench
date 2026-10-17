# data

Nothing in `data/` is committed. `data/raw/` holds files exactly as downloaded; `data/clean/` is
produced from them by `scripts/`, never by hand. If you edit a cleaned file by hand, the pipeline
is broken: put the fix in the script instead.

## Raw files to fetch (put them in `data/raw/`)

| Dataset | Where | Files | License |
|---|---|---|---|
| hinglishNorm (Makhija et al. 2020) | https://github.com/piyushmakhija5/hinglishNorm, folder `dataset/` | `hinglishNorm.json`, `hinglishNorm_trainSet.json`, `hinglishNorm_testSet.json` | CC BY-NC-SA 4.0 |
| SentiMix Hinglish (SemEval-2020 Task 9, Patwa et al. 2020) | Research use; Matt shares the files in Discord, do not re-upload anywhere | `train_14k_split_conll.txt`, `dev_3k_split_conll.txt`, `Hindi_test_unalbelled_conll_updated.txt`, `test_labels_hinglish.txt` | research use only |

hinglishNorm row format: `{id, inputText, tags, normalizedText}`; `tags` is a stringified Python
list with one tag per input token, off by one in about 15% of rows. SentiMix is CoNLL style: one
token and language tag per line (`Hin`, `Eng`, `O`), tweets separated by `meta` lines with id and label.

## Cleaned outputs (written by `scripts/`)

Each cleaning script writes its outputs plus a `provenance.json` next to them recording the input
file hashes, row counts in and out, what was dropped and why, the rules applied, and the script's
git commit.

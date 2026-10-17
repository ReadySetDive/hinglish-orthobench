"""TF-IDF + logistic regression baselines: the two classical models from the proposal. Owner: Charlie.

  python models/tfidf.py            # trains both on SentiMix train, tunes C on dev, prints dev macro-F1

Contract:
  - two classes, WordTfidf and CharTfidf, same interface: fit(texts, labels) -> self;
    predict(texts) -> list of labels; predict_proba(texts) -> array (n, 3) in the order of self.classes_.
  - word: 1-2 gram tokens, lowercase. char: 2-5 gram char_wb. Pick C on dev macro-F1 from a small grid.
  - scikit-learn only. Deterministic (fixed random_state). Fit in minutes on CPU.
  - reads data/clean/sentimix/{train,dev}.jsonl (rows: id, label, toks, tags); until those exist,
    parse data/raw conll files yourself. Text = " ".join(toks).
  - the harness will call fit once and predict on clean and perturbed test sets, so predict must
    accept raw text it has never seen without error.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class WordTfidf:
    def fit(self, texts: list[str], labels: list[str]):
        raise NotImplementedError

    def predict(self, texts: list[str]) -> list[str]:
        raise NotImplementedError

    def predict_proba(self, texts: list[str]):
        raise NotImplementedError


class CharTfidf(WordTfidf):
    pass


if __name__ == "__main__":
    raise NotImplementedError

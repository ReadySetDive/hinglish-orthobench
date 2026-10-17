"""TF-IDF + logistic regression baselines: the two classical models from the proposal. Owner: Charlie.

  python models/tfidf.py      # trains both on SentiMix train, tunes C on dev, prints dev macro-F1

Why: the proposal compares four models (word TF-IDF, char TF-IDF, HingBERT, mmBERT) on clean,
attested-respelled and rule-respelled test sets. These two are the cheap, interpretable end of that
lineup, and char n-grams are expected to shrug off respellings that word features cannot.

Contract:
  - two classes, WordTfidf and CharTfidf, with the same three methods (documented below).
  - scikit-learn only (TfidfVectorizer + LogisticRegression). Deterministic: fixed random_state.
    Both fit in minutes on CPU.
  - data: data.loaders.load_sentimix("train") and ("dev") give list[Example] (dicts); a model sees
    " ".join(ex["toks"]) and ex["label"]. Labels are "negative", "neutral", "positive" and predict_proba
    columns are in that order (data.loaders.LABELS).
  - the harness calls fit once, then predict / predict_proba on the clean test set and on every
    respelled test set, so predict must accept text it has never seen without error.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data.loaders import LABELS, Example, load_sentimix  # noqa: E402


def texts_and_labels(examples: list[Example]) -> tuple[list[str], list[str]]:
    """Example: texts_and_labels(load_sentimix("dev"))."""
    return [" ".join(ex["toks"]) for ex in examples], [ex["label"] for ex in examples]


class WordTfidf:
    """Word-level TF-IDF (lowercase, 1-2 gram, whitespace tokens) + logistic regression.

    Settings to start from: TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2,
    sublinear_tf=True, token_pattern=r"\\S+"), LogisticRegression(max_iter=2000, class_weight=None).
    Pick C from {0.1, 0.3, 1, 3, 10} by dev macro-F1 in fit() if dev data is given, else use C=1.
    """

    def __init__(self, C: float | None = None, random_state: int = 0):
        """C=None means tune on dev inside fit(); a number fixes it. Keep random_state for repeatability."""
        raise NotImplementedError

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None):
        """Fit vectorizer and classifier on train texts. If dev is given and C is None, choose C on
        dev macro-F1 (sklearn.metrics.f1_score(..., average="macro")) and refit on train with it.
        Store the chosen C as self.C and the class order as self.classes_. Return self."""
        raise NotImplementedError

    def predict(self, texts: list[str]) -> list[str]:
        """Return one label string per text, in order. Unseen words simply get no features."""
        raise NotImplementedError

    def predict_proba(self, texts: list[str]):
        """Return an array of shape (len(texts), 3) with class probabilities in the order of
        self.classes_. The harness averages these across models, so rows must sum to 1."""
        raise NotImplementedError


class CharTfidf(WordTfidf):
    """Character-level TF-IDF + logistic regression. Same methods as WordTfidf.

    Settings to start from: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
    min_df=2, sublinear_tf=True). Only the vectorizer differs; reuse the parent's fit/predict if you
    structure WordTfidf around a self._vectorizer() hook.
    """


if __name__ == "__main__":
    # Train both on train, tune C on dev, print dev macro-F1 and chosen C for each. Expected ballpark:
    # word 0.55-0.60, char 0.60-0.65. Also print the 3 most-weighted features per class for the word
    # model as a sanity check (they should look like sentiment words, not tweet ids).
    raise NotImplementedError

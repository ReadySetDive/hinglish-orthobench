"""TF-IDF + logistic regression baselines: the two classical models from the proposal. @charlie.

  python -m models.tfidf      # trains both on SentiMix train, tunes on dev, prints dev macro-F1

Why: the proposal compares four models (word TF-IDF, char TF-IDF, HingMBERT, mmBERT) on clean, attested-respelled
and rule-respelled test sets. These two are the cheap, interpretable end of that lineup, and char n-grams are
expected to shrug off respellings that word features cannot.

Contract:
  - two classes, WordTfidf and CharTfidf, each with fit / predict / predict_proba as documented below. The same
    three methods will wrap the BERT models, so the harness can treat all four alike.
  - scikit-learn only (TfidfVectorizer + LogisticRegression). Fixed random_state so runs repeat.
  - data: data.load_sentimix("train") and ("dev") give list[Tweet]; a model sees " ".join(t["toks"])
    and t["label"]. Labels are "negative", "neutral", "positive" and predict_proba columns are in that order
    (data.LABELS).
  - the harness calls fit once, then predict / predict_proba on the clean test set and on every respelled test
    set, so predict must accept text it has never seen without error.
  - model selection (C, n-gram ranges, whatever you tune) happens on dev only. Never look at test.
"""

from data import LABELS, Tweet, load_sentimix


def texts_and_labels(tweets: list[Tweet]) -> tuple[list[str], list[str]]:
    return [" ".join(t["toks"]) for t in tweets], [t["label"] for t in tweets]


class WordTfidf:
    """Word-level TF-IDF + logistic regression.

    A reasonable starting point: TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2, sublinear_tf=True,
    token_pattern=r"\\S+") and LogisticRegression(max_iter=2000), with C chosen on dev. Change anything that
    dev says to change.
    """

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None):
        """Fit on train. If dev is given, use it to pick hyperparameters, then refit on train. Return self."""
        raise NotImplementedError

    def predict(self, texts: list[str]) -> list[str]:
        """One label string per text, in order."""
        raise NotImplementedError

    def predict_proba(self, texts: list[str]):
        """Array of shape (len(texts), 3), columns in LABELS order, rows summing to 1."""
        raise NotImplementedError


class CharTfidf:
    """Character-level TF-IDF + logistic regression. Same three methods as WordTfidf.

    A reasonable starting point: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
    min_df=2, sublinear_tf=True).
    """

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None):
        raise NotImplementedError

    def predict(self, texts: list[str]) -> list[str]:
        raise NotImplementedError

    def predict_proba(self, texts: list[str]):
        raise NotImplementedError


if __name__ == "__main__":
    # Train both on train, tune on dev, print dev macro-F1 (sklearn.metrics.f1_score(..., average="macro")).
    raise NotImplementedError

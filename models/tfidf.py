import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from data import LABELS, load_sentimix


def _validate_split(texts, labels, name):
    if len(texts) == 0 or len(texts) != len(labels):
        raise ValueError(f"{name} texts and labels must be non-empty and have equal lengths")
    if not set(labels).issubset(LABELS):
        raise ValueError(f"{name} labels must be drawn from {LABELS}")


class _TfidfClassifier:
    analyzer = "word"
    ngram_range = (1, 2)
    c_values = (0.5, 1.0, 2.0)

    def __init__(self, *, random_state: int = 544):
        self.random_state = random_state

    def _classifier(self, c: float) -> LogisticRegression:
        return LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=self.random_state)

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None):
        _validate_split(texts, labels, "train")
        if len(set(labels)) < 2:
            raise ValueError("train must contain at least two sentiment classes")
        if (dev_texts is None) != (dev_labels is None):
            raise ValueError("dev_texts and dev_labels must be supplied together")
        if dev_texts is not None:
            _validate_split(dev_texts, dev_labels, "dev")

        vectorizer = TfidfVectorizer(
            analyzer=self.analyzer, ngram_range=self.ngram_range,
            lowercase=True, min_df=2, sublinear_tf=True,
            token_pattern=r"\S+" if self.analyzer == "word" else None,
        )
        train_features = vectorizer.fit_transform(texts)
        self.best_c_, self.dev_scores_ = 1.0, []
        if dev_texts is not None:
            dev_features = vectorizer.transform(dev_texts)
            best_score = -1.0
            for c in sorted(self.c_values):
                candidate = self._classifier(c).fit(train_features, labels)
                score = float(f1_score(dev_labels, candidate.predict(dev_features),
                                       labels=LABELS, average="macro", zero_division=0))
                self.dev_scores_.append({"C": c, "macro_f1": score})
                if score > best_score:
                    self.best_c_, best_score = c, score

        classifier = self._classifier(self.best_c_).fit(train_features, labels)
        self.pipeline_ = Pipeline([("tfidf", vectorizer), ("clf", classifier)])
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not hasattr(self, "pipeline_"):
            raise NotFittedError(f"Call fit before predicting with {type(self).__name__}")
        probabilities = np.zeros((len(texts), len(LABELS)), dtype=float)
        if len(texts) == 0:
            return probabilities
        raw = self.pipeline_.predict_proba(texts)
        for column, label in enumerate(self.pipeline_.classes_):
            probabilities[:, LABELS.index(label)] = raw[:, column]
        return probabilities


class WordTfidf(_TfidfClassifier):
    pass


class CharTfidf(_TfidfClassifier):
    analyzer = "char_wb"
    ngram_range = (2, 5)


def _metrics(labels, predictions):
    return {
        "macro_f1": float(f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "per_class_f1": dict(zip(LABELS, f1_score(labels, predictions, labels=LABELS,
                                                average=None, zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF baselines on SentiMix train; select C on dev.")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "tfidf")
    args = parser.parse_args(argv)

    train, dev = load_sentimix("train"), load_sentimix("dev")
    train_texts, train_labels = [" ".join(t["toks"]) for t in train], [t["label"] for t in train]
    dev_texts, dev_labels = [" ".join(t["toks"]) for t in dev], [t["label"] for t in dev]
    _validate_split(train_texts, train_labels, "train")
    _validate_split(dev_texts, dev_labels, "dev")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"SentiMix: {len(train)} train, {len(dev)} dev; label order: {LABELS}", flush=True)

    majority = Counter(train_labels).most_common(1)[0][0]
    report = {
        "train_size": len(train), "dev_size": len(dev), "label_order": list(LABELS),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "split_sha256": {name: hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                         for name, rows in (("train", train), ("dev", dev))},
        "majority": {"label": majority, **_metrics(dev_labels, [majority] * len(dev))},
        "models": {},
    }
    print(f"Majority baseline: dev macro-F1={report['majority']['macro_f1']:.4f}", flush=True)

    for name, model_type in (("wordtfidf", WordTfidf), ("chartfidf", CharTfidf)):
        print(f"Training {name} and selecting C on dev...", flush=True)
        model = model_type().fit(train_texts, train_labels, dev_texts, dev_labels)
        probabilities = model.predict_proba(dev_texts)
        predictions = [LABELS[i] for i in probabilities.argmax(axis=1)]
        scores = _metrics(dev_labels, predictions)
        report["models"][name] = {
            **scores, "selected_C": model.best_c_, "dev_candidates": model.dev_scores_,
            "random_state": model.random_state, "analyzer": model.analyzer,
            "ngram_range": list(model.ngram_range), "min_df": 2, "sublinear_tf": True,
            "lowercase": True, "max_iter": 2000, "solver": "lbfgs",
            "n_features": len(model.pipeline_.named_steps["tfidf"].vocabulary_),
        }
        joblib.dump(model.pipeline_, args.output_dir / f"{name}.joblib")
        with (args.output_dir / f"{name}-dev.jsonl").open("w", encoding="utf-8") as output:
            for tweet, prediction, probs in zip(dev, predictions, probabilities):
                output.write(json.dumps({"id": tweet["id"], "gold": tweet["label"],
                                         "prediction": prediction, "probabilities": probs.tolist()},
                                        ensure_ascii=False) + "\n")
        print(f"{name}: C={model.best_c_:g}, dev macro-F1={scores['macro_f1']:.4f}, "
              f"accuracy={scores['accuracy']:.4f}", flush=True)

    (args.output_dir / "scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved scores, pipelines and dev predictions to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

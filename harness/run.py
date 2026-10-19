"""Fit one model on one treated train split; score it on the matching dev and on the treated test sets. @matt.

run("hingbert", 0, train, dev, tests) -> results/runs/hingbert-train-none-s0/ with
  scores.json  {"dev": macro-F1, "test-none": macro-F1, "test-normalization_rule_based": ...}
  probs.json   {"dev": [[p_neg, p_neu, p_pos], ...], "test-none": [...], ...}, rows in tweets.json order, columns data.LABELS
Weights are not kept: refitting is 5 minutes, keeping is 1.2 GB.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from data import LABELS
from harness.cache import cached
from harness.treat import treat
from models import HUB, CharTfidf, Transformer, WordTfidf

TEST_SEED = 0   # every model sees the same test sets; train and dev follow the run's seed
MODELS = {
    "wordtfidf": lambda seed: WordTfidf(),
    "chartfidf": lambda seed: CharTfidf(),
    **{name: lambda seed, name=name: Transformer(name, seed) for name in HUB},
}


def tweets(folder: Path) -> list:
    return json.loads((folder / "tweets.json").read_text(encoding="utf-8"))


def texts(tweets): return [" ".join(t["toks"]) for t in tweets]
def labels(tweets): return [t["label"] for t in tweets]


@cached(out="results/runs/{model}-{train.name}",
        depends_on=lambda model, seed, train, dev, tests: [train, dev, *tests.values(), "models/_base.py", "models/tfidf.py"])
def run(model: str, seed: int, train: Path, dev: Path, tests: dict[str, Path], out: Path) -> None:
    train_tweets, dev_tweets = tweets(train), tweets(dev)
    clf = MODELS[model](seed)
    clf.fit(texts(train_tweets), labels(train_tweets), texts(dev_tweets), labels(dev_tweets))
    sets = {"dev": dev_tweets, **{f"test-{t}": tweets(folder) for t, folder in tests.items()}}
    probs = {name: np.asarray(clf.predict_proba(texts(tw))) for name, tw in sets.items()}
    scores = {name: f1_score(labels(sets[name]), [LABELS[i] for i in p.argmax(axis=1)], average="macro") for name, p in probs.items()}
    (out / "scores.json").write_text(json.dumps(scores))
    (out / "probs.json").write_text(json.dumps({name: p.round(4).tolist() for name, p in probs.items()}))


if __name__ == "__main__":
    print(run("hingbert", 0, treat("train", "none", 0), treat("dev", "none", 0), {"none": treat("test", "none", 0)}))

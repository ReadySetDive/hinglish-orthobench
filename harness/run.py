"""Fit one model on one treated train split; score it on the matching dev and on the treated test sets. @matt.

run("hingbert", 0, train, dev, tests) -> results/runs/hingbert-train-none-s0/ with
  scores.json  {"dev": macro-F1, "test-none": macro-F1, "test-normalization_rule_based": ...}
  probs.json   the class probabilities behind them, rows in tweets.json order, columns in data.LABELS order,
               kept because significance tests between treatments need per-tweet predictions
run("hingbert", 0, train, dev, tests, flags) -> results/runs/hingbert-train-none-s0-final/ for flags at
  results/flags/hingbert/final.json: the same, trained without the train tweets it lists (harness/clean.py)
Weights are not kept: refitting is 5 minutes, keeping is 1.2 GB.
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from data import LABELS
from harness.cache import cached
from harness.treat import treat
from models import HUB, CharTfidf, Transformer, WordTfidf

TEST_SEED = 0   # every model sees the same test sets; train and dev follow the run's seed
MODELS = {
    "wordtfidf": lambda seed: WordTfidf(),   # deterministic: the seed only varies its treated train set
    "chartfidf": lambda seed: CharTfidf(),
    **{name: partial(Transformer, name) for name in HUB},
}


def treated(folder: Path) -> list:
    return json.loads((folder / "tweets.json").read_text(encoding="utf-8"))


def texts(tweets): return [" ".join(tweet["toks"]) for tweet in tweets]
def labels(tweets): return [tweet["label"] for tweet in tweets]


@cached(
    out=lambda model, train, flags, **_: f"results/runs/{model}-{train.name}" + (f"-{flags.stem}" if flags else ""),
    depends_on=lambda train, dev, tests, flags, **_: [
        train,
        dev,
        *tests.values(),
        *([flags] if flags else []),
        "models/_base.py",
        "models/tfidf.py",
    ],
)
def run(
    model: str,
    seed: int,
    train: Path,
    dev: Path,
    tests: dict[str, Path],
    flags: Path | None = None,
    *,
    out: Path,   # filled in by @cached, by keyword
) -> None:
    train_tweets, dev_tweets = treated(train), treated(dev)
    if flags:
        # A respelled copy keeps its tweet's id, so leaving out by id takes a flagged tweet out of every train
        # treatment, its respelled copies included; that is why flagged tweets are left out here and not in treat.
        flagged = set(json.loads(flags.read_text()))
        train_tweets = [tweet for tweet in train_tweets if tweet["id"] not in flagged]
    clf = MODELS[model](seed)
    clf.fit(texts(train_tweets), labels(train_tweets), texts(dev_tweets), labels(dev_tweets))

    scored = {"dev": dev_tweets, **{f"test-{treatment}": treated(folder) for treatment, folder in tests.items()}}
    probs = {name: clf.predict_proba(texts(tweets)) for name, tweets in scored.items()}
    predictions = {name: [LABELS[i] for i in np.argmax(p, axis=1)] for name, p in probs.items()}
    scores = {name: f1_score(labels(scored[name]), predictions[name], average="macro") for name in scored}
    (out / "scores.json").write_text(json.dumps(scores))
    (out / "probs.json").write_text(json.dumps({name: np.round(p, 4).tolist() for name, p in probs.items()}))


if __name__ == "__main__":
    print(run("hingbert", 0, treat("train", "none", 0), treat("dev", "none", 0), {"none": treat("test", "none", 0)}))

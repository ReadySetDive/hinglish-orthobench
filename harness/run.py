"""Fit one model on one treated train split; score it on the matching dev and on every treated test set. @matt.

run("hingbert", "none", 0) -> results/runs/hingbert-none-s0/probs.json:
{"dev": [[p_neg, p_neu, p_pos], ...], "test-none": [...], "test-normalization_rule_based": [...], ...}
Rows follow that set's tweets.json, columns are data.LABELS.
Weights are not kept: refitting is 5 minutes, keeping is 1.2 GB.
"""

import json
from pathlib import Path

import numpy as np

from harness.cache import ROOT, cached
from harness.treat import TREATMENTS
from models import HUB, CharTfidf, Transformer, WordTfidf

TEST_SEED = 0   # every model sees the same test sets; train and dev follow the run's seed
MODELS = {
    "wordtfidf": lambda seed: WordTfidf(),
    "chartfidf": lambda seed: CharTfidf(),
    **{name: lambda seed, name=name: Transformer(name, seed) for name in HUB},
}


def treated(split: str, treatment: str, seed) -> list | None:
    path = ROOT / f"results/treated/{split}-{treatment}-s{seed}/tweets.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def texts(tweets): return [" ".join(t["toks"]) for t in tweets]
def labels(tweets): return [t["label"] for t in tweets]


@cached(out="results/runs/{model}-{train}-s{seed}",
        depends_on=[
            "results/treated/train-{train}-s{seed}", 
            "results/treated/dev-{train}-s{seed}",
            *[f"results/treated/test-{t}-s{TEST_SEED}" for t in TREATMENTS], 
            "models/_base.py", 
            "models/tfidf.py"
            ]
        )
def run(model: str, train: str, seed: int, out: Path) -> None:
    train_tweets, dev_tweets = treated("train", train, seed), treated("dev", train, seed)
    tests = {t: tweets for t in TREATMENTS if (tweets := treated("test", t, TEST_SEED))}
    clf = MODELS[model](seed)
    clf.fit(texts(train_tweets), labels(train_tweets), texts(dev_tweets), labels(dev_tweets))
    probs = {
        "dev": clf.predict_proba(texts(dev_tweets)),
        **{f"test-{t}": clf.predict_proba(texts(tw)) for t, tw in tests.items()},
    }
    (out / "probs.json").write_text(json.dumps({k: np.asarray(v).round(4).tolist() for k, v in probs.items()}))


if __name__ == "__main__":
    print(run("hingbert", "none", 0))

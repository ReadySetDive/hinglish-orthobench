"""The two baselines, word TF-IDF and character TF-IDF (models/tfidf.py), fitted on the original train set (none-train; C chosen on
dev) and scored on every original dev tweet and every dev swap. One model each, no seed.
They read a tweet as its tokens joined by single spaces, not the encoders' text(), as models/tfidf.py's main() and the earlier runs did.
The logits logged are log-probabilities: their softmax is the model's probabilities.
Needs about 12.8 GiB of RAM at peak and about 7 minutes.

Reads   SentiMix train and dev, results/pipeline/dev/swaps.jsonl
Writes  results/pipeline/logs/word-tfidf__none-train.jsonl.gz, character-tfidf__none-train.jsonl.gz
            {tweet_id, swap, logits}: swap is null for the original tweet; logits are [negative, neutral, positive]

  uv run python -m pipeline.tfidf
"""

import gzip
import json
import os

import numpy as np

from data import load_sentimix
from models.tfidf import CharTfidf, WordTfidf
from pipeline.slots import respelled

train, dev = load_sentimix("train"), load_sentimix("dev")
swaps = [json.loads(line) for line in open("results/pipeline/dev/swaps.jsonl", encoding="utf-8")]
dev_toks = {tweet["id"]: tweet["toks"] for tweet in dev}


def swapped_toks(swap):
    """The tweet's tokens with the swap's token respelled; a removed word leaves only its punctuation, if it has any."""
    toks, position = dev_toks[swap["tweet_id"]], swap["position"]
    token_after = respelled(toks[position], swap["after"])
    return toks[:position] + ([token_after] if token_after else []) + toks[position + 1:]


os.makedirs("results/pipeline/logs", exist_ok=True)
for model_name, model in (("word-tfidf", WordTfidf()), ("character-tfidf", CharTfidf())):
    model.fit([" ".join(tweet["toks"]) for tweet in train], [tweet["label"] for tweet in train],
              [" ".join(tweet["toks"]) for tweet in dev], [tweet["label"] for tweet in dev])
    originals = np.log(model.predict_proba([" ".join(tweet["toks"]) for tweet in dev])).tolist()
    swapped = np.log(model.predict_proba([" ".join(swapped_toks(swap)) for swap in swaps])).tolist()
    with gzip.open(f"results/pipeline/logs/{model_name}__none-train.jsonl.gz", "wt", encoding="utf-8", newline="\n") as log:
        log.writelines(json.dumps({"tweet_id": tweet["id"], "swap": None, "logits": logits}) + "\n"
                       for tweet, logits in zip(dev, originals))
        log.writelines(json.dumps({"tweet_id": swap["tweet_id"], "swap": swap["swap"], "logits": logits}) + "\n"
                       for swap, logits in zip(swaps, swapped))
    print(f"{model_name}: C {model.best_c_}, {len(dev)} original dev tweets and {len(swaps)} swaps scored")

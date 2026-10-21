"""Treated copies of SentiMix: one variant function applied to the eligible Hindi tokens. @matt.

A token is eligible when SentiMix tags it Hin and the attested function in the treatment's direction (the
natural_lang one, hinglishNorm's spellings) respells it, so a rule-based treatment and its attested twin change
exactly the same positions. Tokens keep their punctuation: "Badhai!!" -> f("badhai") + "!!". Everything else
stays as published. treat("test", "normalization_rule_based", 0) -> results/treated/test-normalization_rule_based-s0/

Denormalized train is augmentation: every original tweet plus a respelled copy of each tweet that changed.
none_duplicated is its control, the same extra copies left unchanged, so a gain from augmentation can be told
apart from a gain from training on more copies. Dev and test are never augmented.
"""

import json
import random
import string
from pathlib import Path

from data import Tweet, load_sentimix
from harness.cache import cached
from variants.denormalization_natural_lang import denormalization_natural_lang
from variants.denormalization_rule_based import denormalization_rule_based
from variants.normalization_natural_lang import normalization_natural_lang
from variants.normalization_rule_based import normalization_rule_based
from variants.severity import levenshtein

VARIANTS = {f.__name__: f for f in (
    normalization_rule_based,
    normalization_natural_lang,
    denormalization_rule_based,
    denormalization_natural_lang,
)}
TREATMENTS = (   # every test set gets each of these; this is the paper's grid order
    "normalization_natural_lang",
    # "normalization_rule_based",   # disabled until variants/normalization_rule_based.py is implemented
    "none",
    "denormalization_natural_lang",
    "denormalization_rule_based",
)
TRAIN_TREATMENTS = (
    "normalization_natural_lang",
    # "normalization_rule_based",   # disabled until variants/normalization_rule_based.py is implemented
    "none",
    "none_duplicated",
    "denormalization_natural_lang",
    "denormalization_rule_based",
)
MAX_STEPS = 5   # rule-based denormalization steps tried when matching the attested edit's size


@cached(out="results/treated/{split}-{treatment}-s{seed}", depends_on=[
    "data/raw/sentimix",   # not all of data/raw: hashing the 2.5 GB HingCorpus tarball on every call is slow
    "data/_raw.py",
    "data/loaders.py",
    "variants",
    "harness/treat.py",
])
def treat(split: str, treatment: str, seed: int, out: Path) -> None:
    published = load_sentimix(split)
    random.seed(seed)
    if treatment == "none" or (treatment == "none_duplicated" and split != "train"):
        tweets = published
    elif treatment == "none_duplicated":
        tweets = published + [
            original for original in published
            if respelled(original, "denormalization_natural_lang") != original
        ]
    elif treatment.startswith("denormalization") and split == "train":
        tweets = published + [copy for original in published if (copy := respelled(original, treatment)) != original]
    else:
        tweets = [respelled(original, treatment) for original in published]
    (out / "tweets.json").write_text(json.dumps(tweets, ensure_ascii=False), encoding="utf-8")


def respelled(tweet: Tweet, treatment: str) -> Tweet:
    tokens = [respelled_token(token, tag, treatment) for token, tag in zip(tweet["toks"], tweet["tags"])]
    return {**tweet, "toks": tokens}


def respelled_token(token: str, tag: str, treatment: str) -> str:
    variant = VARIANTS[treatment]
    attested = VARIANTS[treatment.split("_")[0] + "_natural_lang"]
    by_attested = respell(token, attested) if tag == "Hin" else token
    if by_attested == token or variant is attested:
        return by_attested
    if treatment.startswith("normalization"):
        return respell(token, variant)
    # denormalizers move one step per call: take as many steps as bring the edit closest to the attested one's
    # size, so the twins differ in which letters change, not how many. On a tie, fewer steps win.
    steps = [respell(token, variant)]
    while len(steps) < MAX_STEPS:
        steps.append(respell(steps[-1], variant))
    attested_distance = levenshtein(token, by_attested)
    return min(steps, key=lambda step: abs(levenshtein(token, step) - attested_distance))


def respell(token: str, variant) -> str:
    core = token.strip(string.punctuation)
    new_core = variant(core.lower())
    if new_core == core.lower():
        return token   # unchanged spelling keeps its original case, so it doesn't count as a change
    # replace the first occurrence: only punctuation precedes the core
    return token.replace(core, new_core, 1)


if __name__ == "__main__":
    print(treat("dev", "none", 0), respell("Badhai!!", str.upper))

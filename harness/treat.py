"""Treated copies of SentiMix: one variant function applied to the eligible Hindi tokens. @matt.

A token is eligible when SentiMix tags it Hin and the attested function in the treatment's direction (the
natural_lang one, hinglishNorm's spellings) respells it, so a rule-based treatment and its attested twin change
exactly the same positions. Tokens keep their punctuation: "Badhai!!" -> f("badhai") + "!!". Everything else
stays as published. treat("test", "normalization_rule_based", 0) -> results/treated/test-normalization_rule_based-s0/
"""

import json
import random
import string
from pathlib import Path

from data import load_sentimix
from harness.cache import cached
from variants.denormalization_natural_lang import denormalization_natural_lang
from variants.denormalization_rule_based import denormalization_rule_based
from variants.normalization_natural_lang import normalization_natural_lang
from variants.normalization_rule_based import normalization_rule_based

VARIANTS = {f.__name__: f for f in (
    normalization_rule_based,
    normalization_natural_lang,
    denormalization_rule_based,
    denormalization_natural_lang,
)}
TREATMENTS = ("none", *VARIANTS)


@cached(out="results/treated/{split}-{treatment}-s{seed}", depends_on=[
    "data/raw/sentimix",   # not all of data/raw: hashing the 2.5 GB HingCorpus tarball on every call is slow
    "data/_raw.py",
    "data/loaders.py",
    "variants",
    "harness/treat.py",
])
def treat(split: str, treatment: str, seed: int, out: Path) -> None:
    tweets = load_sentimix(split)
    if treatment != "none":
        variant = VARIANTS[treatment]
        attested = VARIANTS[treatment.split("_")[0] + "_natural_lang"]
        random.seed(seed)
        for tweet in tweets:
            for i, (token, tag) in enumerate(zip(tweet["toks"], tweet["tags"])):
                if tag != "Hin":
                    continue
                by_attested = respell(token, attested)
                if by_attested != token:   # eligible: both twins change exactly these positions
                    tweet["toks"][i] = by_attested if variant is attested else respell(token, variant)
    (out / "tweets.json").write_text(json.dumps(tweets, ensure_ascii=False), encoding="utf-8")


def respell(token: str, variant) -> str:
    core = token.strip(string.punctuation)
    # replace the first occurrence: only punctuation precedes the core
    return token.replace(core, variant(core.lower()), 1)


if __name__ == "__main__":
    print(treat("dev", "none", 0), respell("Badhai!!", str.upper))

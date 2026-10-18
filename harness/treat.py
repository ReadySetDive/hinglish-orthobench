"""Treated copies of SentiMix: one variant function applied to the eligible Hindi tokens. @matt.

A token is eligible when SentiMix tags it Hin and the treatment's attested twin (the natural_lang function in the
same direction) respells it, so a rule-based treatment and its twin change exactly the same positions. Tokens
keep their punctuation: "Badhai!!" -> f("badhai") + "!!". Everything else stays as published.
treat("test", "normalization_rule_based", 0) -> results/treated/test-normalization_rule_based-s0/tweets.json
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

TREATMENTS = (
    "none",
    "normalization_rule_based",
    "normalization_natural_lang",
    "denormalization_rule_based",
    "denormalization_natural_lang",
)
FUNCTION = {f.__name__: f for f in (
    normalization_rule_based,
    normalization_natural_lang,
    denormalization_rule_based,
    denormalization_natural_lang,
)}
TWIN = {name: FUNCTION[name.split("_")[0] + "_natural_lang"] for name in FUNCTION}


@cached(out="results/treated/{split}-{treatment}-s{seed}",
        depends_on=["data/raw/sentimix", "data/_raw.py", "data/loaders.py", "variants"])
def treat(split: str, treatment: str, seed: int, out: Path) -> None:
    tweets = load_sentimix(split)
    if treatment != "none":
        random.seed(seed)
        for tweet in tweets:
            attested = [respell(tok, TWIN[treatment]) if tag == "Hin" else tok
                        for tok, tag in zip(tweet["toks"], tweet["tags"])]
            if treatment.endswith("natural_lang"):
                tweet["toks"] = attested
            else:
                tweet["toks"] = [respell(tok, FUNCTION[treatment]) if tok != new else tok
                                 for tok, new in zip(tweet["toks"], attested)]
    (out / "tweets.json").write_text(json.dumps(tweets, ensure_ascii=False), encoding="utf-8")


def respell(tok: str, f) -> str:
    core = tok.strip(string.punctuation)
    return tok.replace(core, f(core.lower()), 1) if core else tok


if __name__ == "__main__":
    print(treat("dev", "none", 0), respell("Badhai!!", str.upper))

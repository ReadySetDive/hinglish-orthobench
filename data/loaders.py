"""The two dataset loaders. @shail. Everything downstream reads data through these, never from files.

    from data import load_sentimix, load_hinglishnorm
    train = load_sentimix("train")        # list[Tweet]
    rows = load_hinglishnorm()            # list[Row]

load_sentimix_raw and load_hinglishnorm_raw (imported above) return the published datasets as lists of Tweet
and Row (types in data/schema.py). Take those and return them cleaned, same types.
"""

from typing import Literal

from data._raw import load_hinglishnorm_raw, load_sentimix_raw
from data.schema import Row, Tweet


def load_sentimix(split: Literal["train", "dev", "test"]) -> list[Tweet]:
    """14,000 / 3,000 / 3,000 tweets for train / dev / test."""
    raise NotImplementedError


def load_hinglishnorm(split: Literal["all", "train", "test"] = "all") -> list[Row]:
    """"all" is the full 13,494-row file; "train" and "test" are the upstream split."""
    raise NotImplementedError

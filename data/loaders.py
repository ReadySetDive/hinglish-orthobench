"""The two dataset loaders. @shail. Everything downstream reads data through these, never from files.

    from data import load_sentimix, load_hinglishnorm
    train = load_sentimix("train")        # list[Tweet]
    rows = load_hinglishnorm()            # list[Row]

Take the raw datasets in data/raw/ (from data/download.py) and return them cleaned, in their native shape
(types in data/schema.py). What cleaning means is your call. load_sentimix_raw and load_hinglishnorm_raw
below already read the files with the known corrections (SentiMix test mojibake and separate label CSV,
hinglishNorm stringified tags); use them or not.
"""

from typing import Literal

from ._raw import load_hinglishnorm_raw, load_sentimix_raw
from .schema import Row, Tweet


def load_sentimix(split: Literal["train", "dev", "test"]) -> list[Tweet]:
    """14,000 / 3,000 / 3,000 tweets for train / dev / test."""
    raise NotImplementedError


def load_hinglishnorm(split: Literal["all", "train", "test"] = "all") -> list[Row]:
    """"all" is the full 13,494-row file; "train" and "test" are the upstream split."""
    raise NotImplementedError

"""Public, schema-preserving loaders for the published datasets.

Cleaning is deliberately limited to text formatting: Unicode NFC, control
characters replaced with spaces, and repeated whitespace collapsed and
stripped. Token boundaries, orthographic forms, and all annotations remain
untouched.
"""

from __future__ import annotations

import unicodedata
from typing import Literal

from data._raw import load_hinglishnorm_raw, load_sentimix_raw
from data.schema import Row, Tweet


def _clean_text(text: str) -> str:
    """Normalize formatting without changing visible spelling or punctuation."""
    if not isinstance(text, str):
        raise TypeError(f"text fields must be str, got {type(text).__name__}")

    text = unicodedata.normalize("NFC", text)
    text = "".join(" " if unicodedata.category(char) == "Cc" else char for char in text)
    return " ".join(text.split())


def _clean_tweet(tweet: Tweet) -> Tweet:
    """Return a cleaned copy while retaining each original token and tag slot."""
    return {
        **tweet,
        "toks": [_clean_text(token) for token in tweet["toks"]],
        "tags": list(tweet["tags"]),
    }


def _clean_hinglishnorm_row(row: Row) -> Row:
    """Return a cleaned copy while preserving IDs and gold annotation tags."""
    return {
        **row,
        "inputText": _clean_text(row["inputText"]),
        "normalizedText": _clean_text(row["normalizedText"]),
        "tags": list(row["tags"]),
    }


def load_sentimix(split: Literal["train", "dev", "test"]) -> list[Tweet]:
    """Return a cleaned SentiMix split, retaining the published tokenization."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"unsupported SentiMix split {split!r}; expected 'train', 'dev', or 'test'")
    return [_clean_tweet(tweet) for tweet in load_sentimix_raw(split)]


def load_hinglishnorm(split: Literal["all", "train", "test"] = "all") -> list[Row]:
    """Return cleaned HinglishNorm rows with published targets and tags intact."""
    if split not in ("all", "train", "test"):
        raise ValueError(f"unsupported HinglishNorm split {split!r}; expected 'all', 'train', or 'test'")
    return [_clean_hinglishnorm_row(row) for row in load_hinglishnorm_raw(split)]

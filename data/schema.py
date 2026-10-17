"""The row types both datasets come back as. @matt. Shared by data/loaders.py and data/_raw.py."""

from typing import Literal, TypedDict

Label = Literal["negative", "neutral", "positive"]
LABELS: tuple[Label, ...] = ("negative", "neutral", "positive")   # column order for probabilities everywhere


class Tweet(TypedDict):
    """One SentiMix tweet, as in the CoNLL file. toks and tags have the same length."""
    id: str
    label: Label
    toks: list[str]      # pre-tokenized by the task organizers
    tags: list[str]      # per-token language tag as published: "Hin", "Eng", "O" or "EMT"


class Row(TypedDict):
    """One hinglishNorm row, as in the JSON file. Keys keep their upstream names."""
    id: int
    inputText: str       # what a person wrote
    tags: list[str]      # upstream per-token annotation, parsed from its string form
    normalizedText: str  # the annotators' normalized sentence; token count can differ from inputText

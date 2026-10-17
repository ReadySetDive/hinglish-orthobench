"""The two dataset loaders. Owner: Shail (with scripts/clean_*.py, which write what these read).

Everything downstream reads data through these two functions, never from raw files:

    from data.loaders import load_sentimix, load_hinglishnorm

    train = load_sentimix("train")       # list of tweets
    " ".join(train[0]["toks"])           # "Bahut achha laga yaar"
    train[0]["label"]                    # "positive"

    pairs = load_hinglishnorm()          # list of sentence pairs
    list(zip(pairs[0]["raw_toks"], pairs[0]["norm_toks"]))   # [("bht", "bahut"), ("achha", "accha"), ...]
"""

from pathlib import Path
from typing import Literal, TypedDict

REPO = Path(__file__).resolve().parents[1]
CLEAN = REPO / "data" / "clean"

Label = Literal["negative", "neutral", "positive"]
LABELS: tuple[Label, ...] = ("negative", "neutral", "positive")   # column order for probabilities everywhere


class Example(TypedDict):
    """One SentiMix tweet. toks and tags have the same length."""
    id: str
    label: Label
    toks: list[str]                      # tokens as in the CoNLL file
    tags: list[Literal["Hin", "Eng", "O"]]   # one language tag per token


class Pair(TypedDict):
    """One hinglishNorm sentence, token-aligned: raw_toks[i] is what a person wrote, norm_toks[i] is
    what the annotators normalized it to. All three lists have the same length, tokens lowercased."""
    id: str
    raw_toks: list[str]
    norm_toks: list[str]
    tags: list[str]                      # upstream per-token tags


def load_sentimix(split: Literal["train", "dev", "test"]) -> list[Example]:
    """Load one SentiMix split from data/clean/sentimix/<split>.jsonl, one Example per line.

    >>> dev = load_sentimix("dev")
    >>> len(dev)
    3000
    """
    raise NotImplementedError


def load_hinglishnorm(split: Literal["all", "train", "test"] = "all") -> list[Pair]:
    """Load hinglishNorm sentence pairs from data/clean/hinglishnorm/<split>.jsonl, one Pair per line.

    "all" is every usable row; "train" and "test" are the upstream split.

    >>> pairs = load_hinglishnorm()
    >>> pairs[0]["raw_toks"][0]
    'bht'
    """
    raise NotImplementedError


if __name__ == "__main__":
    for split in ("train", "dev", "test"):
        rows = load_sentimix(split)
        print(f"sentimix/{split}: {len(rows)} rows, first: {' '.join(rows[0]['toks'])[:60]!r}")
    pairs = load_hinglishnorm()
    print(f"hinglishnorm/all: {len(pairs)} rows")

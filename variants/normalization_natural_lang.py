"""normalization_natural_lang: see README.md (repo root) for the contract shared by all four functions."""

import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def normalization_natural_lang(word: str, rng: random.Random) -> str:
    """Move one Hindi word toward its standard spelling using hinglishNorm.

    hinglishNorm pairs raw chat text with annotator-normalized text. Build a word -> standard
    form map from aligned pairs, decide how to handle conflicts (one raw word normalized two ways)
    and chains (a -> b, b -> c), and load it once at module level.
    Must be idempotent: f(f(w)) == f(w). `rng` may be ignored. Unknown words come back unchanged.

    Args:
        word: one lowercase Latin-alphabet Hindi token.
        rng: random.Random; route every random choice through it.

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    _rng = random.Random(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", normalization_natural_lang(_w, _rng))

"""normalization_rule_based: see README.md (repo root) for the contract shared by all four functions."""

import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def normalization_rule_based(word: str, rng: random.Random) -> str:
    """Move one Hindi word toward a standard spelling using hand-written rules only.

    Examples of the kind of thing to consider (your call, after reading the literature):
    collapse repeated letters ("achhaaa" -> "achha"), canonical phonetic groups
    ("ph" vs "f", "ee" vs "i", "w" vs "v"), trailing-vowel conventions.
    Must be idempotent: f(f(w)) == f(w). `rng` is unused and may be ignored.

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
        print(_w, "->", normalization_rule_based(_w, _rng))

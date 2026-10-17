"""denormalization_natural_lang: see README.md (repo root) for the contract shared by all four functions."""

import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def denormalization_natural_lang(word: str, rng: random.Random) -> str:
    """Move one Hindi word one step toward a rarer attested spelling using hinglishNorm.

    Use the same raw <-> normalized pairs as normalization_natural_lang but in reverse: from a
    word, pick (with `rng`) another spelling people actually wrote for it. Decide what "one step
    rarer" means (e.g. next-less-frequent variant by corpus count) and document it. Chaining
    f(f(w)) should reach rarer forms than f(w). Words with no attested variant come back unchanged.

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
        print(_w, "->", denormalization_natural_lang(_w, _rng))

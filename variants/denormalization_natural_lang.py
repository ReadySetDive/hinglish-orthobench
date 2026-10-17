"""denormalization_natural_lang. @medini. Contract: variants/README.md."""

import random

from data import load_hinglishnorm

ROWS = load_hinglishnorm()   # list[Row]: {id, inputText, tags, normalizedText}


def denormalization_natural_lang(word: str) -> str:
    """Move one Hindi word one step toward a rarer attested spelling using hinglishNorm.

    Each row pairs what a person wrote (inputText) with the annotators' normalized sentence (normalizedText).
    Run that relationship in reverse: from a word, pick (random.choice) another spelling people actually
    wrote for it. How you align sentences into word pairs, and what "one step rarer" means (for example the
    next-less-frequent variant by count), is yours to decide; say it in this docstring. Chaining f(f(w)) should
    reach rarer forms than f(w). Words with no attested variant come back unchanged.

    Args:
        word: one lowercase Hindi token (see README for what it can contain).

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", denormalization_natural_lang(_w))

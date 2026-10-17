"""normalization_natural_lang. @samruddhi. Contract: variants/README.md."""

import random

from data import load_hinglishnorm

ROWS = load_hinglishnorm()   # list[Row]: {id, inputText, tags, normalizedText}


def normalization_natural_lang(word: str) -> str:
    """Move one Hindi word toward its standard spelling using hinglishNorm.

    Each row pairs what a person wrote (inputText) with the annotators' normalized sentence (normalizedText).
    How you get from sentence pairs to a word -> standard-form map is yours to decide, including how to
    handle rows whose token counts differ, conflicts (one raw word normalized two ways) and chains
    (a -> b, b -> c). Must be idempotent: f(f(w)) == f(w). No randomness needed. Unknown words come back
    unchanged.

    Args:
        word: one lowercase Hindi token (see README for what it can contain).

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", normalization_natural_lang(_w))

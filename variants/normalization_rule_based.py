"""normalization_rule_based. @vaibhav. Contract: variants/README.md."""

import random


def normalization_rule_based(word: str) -> str:
    """Move one Hindi word toward a standard spelling using hand-written rules only.

    Which rules is your call. Things people have used: collapsing repeated letters ("achhaaa" -> "achha"),
    picking one side of a phonetic pair ("ph"/"f", "ee"/"i", "w"/"v"), trailing-vowel conventions.
    Must be idempotent: f(f(w)) == f(w). No randomness needed.

    Args:
        word: one lowercase Hindi token (see README for what it can contain).

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", normalization_rule_based(_w))

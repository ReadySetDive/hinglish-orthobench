"""denormalization_rule_based. @vraj. Contract: variants/README.md."""

import random


def denormalization_rule_based(word: str) -> str:
    """Move one Hindi word one step toward a rarer spelling using hand-written rules only.

    Each call applies ONE edit chosen with random.choice, so calling it twice gives a two-edit respelling.
    The reference point is AdvCodeMix (Das et al. 2022, https://arxiv.org/abs/2111.00350): phonetic swaps,
    vowel drops, letter repeats. Go beyond it if you find better-motivated rules.
    Return `word` unchanged only if no rule applies.

    Args:
        word: one lowercase Hindi token (see README for what it can contain).

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", denormalization_rule_based(_w))

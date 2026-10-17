"""denormalization_rule_based: see README.md (repo root) for the contract shared by all four functions."""

import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def denormalization_rule_based(word: str, rng: random.Random) -> str:
    """Move one Hindi word one step toward a rarer spelling using hand-written rules only.

    Each call applies ONE edit chosen with `rng` (e.g. swap a phonetic group, repeat a letter,
    drop a vowel), so calling it twice gives a two-edit respelling. Our reference point is
    AdvCodeMix (Das et al. 2022); go beyond it if the literature suggests better rules.
    Return `word` unchanged only if no rule applies.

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
        print(_w, "->", denormalization_rule_based(_w, _rng))

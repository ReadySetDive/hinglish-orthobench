"""normalization_rule_based

Contract, same for all variant functions:
  - word: one lowercase Latin-alphabet token the harness already decided is a Hindi word.
  - return the new lowercase spelling, or word unchanged if nothing applies. Never None, never raise.
  - every random choice goes through rng (random.Random), never the global random module.
  - normalizers are idempotent: f(f(w)) == f(w). Denormalizers move one step per call, so f(f(w)) is
    two steps rarer.
  - no printing, no file writes. Load resources once, lazily, at module level; the call runs ~26k
    times per test set. Data lives in data/raw (as downloaded) or data/clean (from scripts/);
    resolve paths from REPO, not the working directory.
  - keep helpers in this file; the harness imports only the public function.
  - docstring: what rules or data you use, what you leave alone, one example, what you read.
"""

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

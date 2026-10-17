"""denormalization_natural_lang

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

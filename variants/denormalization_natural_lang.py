"""denormalization_natural_lang

Contract, same for all variant functions:
  - word: one lowercase Latin-alphabet token the harness already decided is a Hindi word.
  - return the new lowercase spelling, or word unchanged if nothing applies. Never None, never raise.
  - if you need randomness, use the global random module (random.random(), random.choice(...))
    and nothing else: no numpy random, no random.Random() of your own, no seeding inside the
    function. The harness seeds random once per run, which is what makes results reproducible.
  - normalizers are idempotent: f(f(w)) == f(w). Denormalizers move one step per call, so f(f(w)) is
    two steps rarer.
  - no printing, no file writes. Load resources once, lazily, at module level; the call runs ~26k
    times per test set. Data lives in data/raw (as downloaded) or data/clean (from scripts/);
    resolve paths from REPO, not the working directory.
  - keep helpers in this file; the harness imports only the public function.
  - docstring: what rules or data you use, what you leave alone, one example, what you read.
"""

import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data.loaders import load_hinglishnorm  # noqa: E402  list[Pair]; see its docstring


def denormalization_natural_lang(word: str) -> str:
    """Move one Hindi word one step toward a rarer attested spelling using hinglishNorm.

    Data: load_hinglishnorm() gives sentence pairs with raw_toks aligned to norm_toks. Group raw
    spellings by their normalized form (zip raw_toks with norm_toks where they differ, counted) and run the map in reverse:
    from a word, pick (random.choice) another spelling people actually wrote for it. Decide what "one step
    rarer" means (e.g. next-less-frequent variant by corpus count) and document it. Chaining
    f(f(w)) should reach rarer forms than f(w). Words with no attested variant come back unchanged.

    Args:
        word: one lowercase Latin-alphabet Hindi token.

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", denormalization_natural_lang(_w))

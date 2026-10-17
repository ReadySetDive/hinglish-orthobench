"""normalization_natural_lang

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


def normalization_natural_lang(word: str) -> str:
    """Move one Hindi word toward its standard spelling using hinglishNorm.

    Data: load_hinglishnorm() gives sentence pairs with raw_toks aligned to norm_toks; zip(raw_toks,
    norm_toks) where the two differ gives the (raw, normalized) words the annotators changed. Build a raw word ->
    standard form map from those, decide how to handle conflicts (one raw word normalized two
    ways) and chains (a -> b, b -> c), and build it once at module level.
    Must be idempotent: f(f(w)) == f(w). No randomness needed. Unknown words come back unchanged.

    Args:
        word: one lowercase Latin-alphabet Hindi token.

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    raise NotImplementedError


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", normalization_natural_lang(_w))

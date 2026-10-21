"""denormalization_natural_lang. @medini. Contract: variants/README.md."""

import ast
import random
import re
from collections import Counter, defaultdict

from data import load_hinglishnorm

ROWS = load_hinglishnorm() 

_TOKEN_RE = re.compile(r"[a-z]+")


def _tokens(text):
    return _TOKEN_RE.findall(str(text).lower())


def _parse_tags(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    return value if isinstance(value, (list, tuple)) else None


def _build_steps(rows):
    families = defaultdict(Counter)

    for row in rows:
        raw = _tokens(row.get("inputText", ""))
        normalized = _tokens(row.get("normalizedText", ""))
        tags = _parse_tags(row.get("tags", []))

        
        if not tags or len(raw) != len(normalized) or len(tags) != len(raw):
            continue

        for original, canonical, tag in zip(raw, normalized, tags):
            if tag == "Hindi":
                families[canonical][original] += 1

   
    owners = defaultdict(set)
    for canonical, counts in families.items():
        for spelling in counts:
            owners[spelling].add(canonical)

    
    steps = {}
    for canonical, counts in families.items():
        safe = {
            spelling: count
            for spelling, count in counts.items()
            if owners[spelling] == {canonical}
        }
        if len(safe) < 2:
            continue

        tiers = defaultdict(list)
        for spelling, count in safe.items():
            tiers[count].append(spelling)

        frequencies = sorted(tiers, reverse=True)
        for higher, lower in zip(frequencies, frequencies[1:]):
            choices = tuple(sorted(tiers[lower]))
            for spelling in tiers[higher]:
                steps[spelling] = choices

    return steps



_RARITY_STEPS = _build_steps(ROWS)


def denormalization_natural_lang(word: str) -> str:
    """Move one Hindi word one step toward a rarer attested spelling using hinglishNorm.

    Align inputText and normalizedText positionally only when both token lists
    and the Hindi/other tag list have identical lengths. Count each Hindi-tagged
    inputText token (including tokens identical to normalizedText) within its
    normalizedText spelling family. Skip split/merged or malformed rows.

    Within each family, rank attested input spellings by decreasing count.
    For a given spelling, use random.choice to select from the immediately
    next *strictly lower-frequency tier*. Equally frequent spellings occupy
    the same tier. Exclude spellings appearing in multiple normalized families
    so that repeated calls cannot switch families. Thus, whenever a change
    occurs, f(f(w)) progresses to a strictly rarer observed spelling; once no
    rarer tier exists, the word remains unchanged.

    Args:
        word: One lowercase Hindi token containing Latin letters a-z.

    Returns:
        The next rarer attested lowercase spelling, or word unchanged.
    """
    candidates = _RARITY_STEPS.get(word)
    return random.choice(candidates) if candidates else word


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", denormalization_natural_lang(_w))

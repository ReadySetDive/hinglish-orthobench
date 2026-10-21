"""denormalization_rule_based. @vraj.

Rule families (from handbook Step 14):
  1. Vowel deletion       – drop one vowel (not the only vowel in a short token)
  2. Approved vowel swap   – swap a vowel cluster for a phonetically plausible variant
  3. Consonant doubling/reduction – double or un-double a consonant (medial only)
  4. h insertion/deletion  – insert or remove aspirate 'h' after stop/nasal consonants
  5. Final vowel extension – append one extra vowel at the end

Sampling: a rule *family* is chosen uniformly at random from those with at least
one applicable candidate, then one candidate is chosen within that family. This
avoids over-representing families that generate many candidates.

Each call applies exactly ONE edit, producing a one-step-rarer spelling.
Calling f(f(w)) gives a two-step respelling. Words with no applicable rule
come back unchanged.

Example: "achha" could become "acha" (h deletion), "achaa" (final vowel ext), etc.
"""

import random


VOWELS = set("aeiou")
CONSONANTS = set("bcdfghjklmnpqrstvwxyz")
DOUBLING_CONSONANTS = set("bcddghjkklmnprstv")
ASPIRATABLE = set("kgctdpb")


VOWEL_SWAP_TABLE: dict[str, list[str]] = {
    # short/long vowel confusion
    "a":   ["e"],           # acha/echa – schwa confusion
    "e":   ["i"],           # teri/tiri
    "i":   ["ee", "e"],     # din/deen, dil/del
    "ee":  ["i"],           # nahi/nahee -> nahi
    "o":   ["u"],           # bohot/buhut
    "u":   ["o", "oo"],     # bahut/bahot, khush/khoosh
    "oo":  ["u"],           # khoob/khub
    # diphthong variation
    "au":  ["o", "ou"],     # kaun/kon, kaunsa/kounsa
    "ou":  ["au"],
    "ai":  ["ei", "ae"],    # bhai/bhei
    "ei":  ["ai"],
    "ae":  ["ai"],
    "aa":  ["a"],           # achaa/acha
}


def _vowel_positions(word: str) -> list[int]:
    """Return indices of vowel characters in the word."""
    return [i for i, ch in enumerate(word) if ch in VOWELS]


def _count_vowels(word: str) -> int:
    return sum(1 for ch in word if ch in VOWELS)


# ---------------------------------------------------------------------------
# individual rule generators – each returns a list of candidate spellings
# ---------------------------------------------------------------------------

def _candidates_vowel_deletion(word: str) -> list[str]:
    """Drop one vowel character, but never leave a word with zero vowels.

    Safety: do not delete the only vowel in a short token.
    """
    if len(word) <= 2:
        return []
    positions = _vowel_positions(word)
    if len(positions) <= 1:
        return []  # would remove the only vowel
    results = []
    for i in positions:
        if i == 0:
            continue
        candidate = word[:i] + word[i + 1:]
        if candidate and candidate != word and _count_vowels(candidate) >= 1:
            results.append(candidate)
    return results


def _candidates_vowel_swap(word: str) -> list[str]:
    results = []
    # sort keys longest-first so multi-char clusters match before singles
    for pattern in sorted(VOWEL_SWAP_TABLE, key=len, reverse=True):
        start = 0
        while True:
            idx = word.find(pattern, start)
            if idx == -1:
                break
            for replacement in VOWEL_SWAP_TABLE[pattern]:
                candidate = word[:idx] + replacement + word[idx + len(pattern):]
                if candidate != word:
                    results.append(candidate)
            start = idx + 1
    return results


def _candidates_consonant_doubling(word: str) -> list[str]:
    results = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in DOUBLING_CONSONANTS:
            is_initial = (i == 0)
            is_final = (i == len(word) - 1)

            if i + 1 < len(word) and word[i + 1] == ch:
                candidate = word[:i] + ch + word[i + 2:]
                if candidate != word:
                    results.append(candidate)
                i += 1  # skip the second of the pair
            elif not is_initial and not is_final:
                if (i > 0 and word[i - 1] == ch):
                    pass 
                else:
                    candidate = word[:i] + ch + ch + word[i + 1:]
                    if candidate != word:
                        results.append(candidate)
        i += 1
    return results


def _candidates_h_insertion_deletion(word: str) -> list[str]:
    """Insert or delete aspirate 'h' after consonants where aspiration is
    phonetically meaningful in Hindi (k/kh, g/gh, ch/chh, t/th, d/dh, p/ph, b/bh).

    This covers common variation like achha/acha, bhai/bai, thik/tik, etc.
    """
    results = []
    for i in range(len(word)):
        if word[i] == "h" and i > 0 and word[i - 1] in ASPIRATABLE:

            candidate = word[:i] + word[i + 1:]
            if candidate and candidate != word:
                results.append(candidate)
        elif word[i] in ASPIRATABLE and 0 < i < len(word) - 1:
            if word[i + 1] != "h" and word[i + 1] in VOWELS:
                candidate = word[:i + 1] + "h" + word[i + 1:]
                if candidate != word:
                    results.append(candidate)
    return results


def _candidates_final_vowel_extension(word: str) -> list[str]:
    """Append one extra copy of the final character if it is a vowel.

    Limit to one extra character per call, e.g. acha -> achaa.
    """
    if not word:
        return []
    if word[-1] in VOWELS:
        return [word + word[-1]]
    return []


# main function

_RULE_GENERATORS = [
    _candidates_vowel_deletion,
    _candidates_vowel_swap,
    _candidates_consonant_doubling,
    _candidates_h_insertion_deletion,
    _candidates_final_vowel_extension,
]


def denormalization_rule_based(word: str) -> str:

    if len(word) <= 1 or not word.isalpha():
        return word


    applicable: list[list[str]] = []
    for gen in _RULE_GENERATORS:
        candidates = gen(word)
        if candidates:
            applicable.append(candidates)

    if not applicable:
        return word


    family = random.choice(applicable)
    return random.choice(family)


if __name__ == "__main__":
    random.seed(0)
    for _w in ["achha", "bahut", "nahi", "kyun", "pyaar"]:
        print(_w, "->", denormalization_rule_based(_w))

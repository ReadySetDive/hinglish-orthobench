"""normalization_rule_based. @vaibhav. Contract: variants/README.md."""

import re


_TOKEN = re.compile(r"[a-z]+")
_REPETITIONS = re.compile(r"([a-z])\1{2,}")
_TRAILING_VOWELS = re.compile(r"([aeiou])\1+$")

# Hand-written whole-token aliases, not a dataset lookup. Keep aspiration,
# gemination, and long vowels unless the complete spelling is recognized.
_SPELLINGS = {
    "nahi": ("nahi", "nhi", "nahee", "nahin", "naheen", "nehin"),
    "bahut": ("bahut", "bahutt", "bahot", "bahott", "bohot", "bohott", "bohut", "bohutt"),
    "kyun": ("kyun", "kyu", "kyoon", "kyoo", "kyoun", "kyon"),
    "pyaar": ("pyaar", "pyar", "piyaar", "piyar"),
    "achha": ("achha", "acha", "accha", "achcha"),
    "thik": ("thik", "theek"),
    "khub": ("khub", "khoob"),
    "dur": ("dur", "door"),
    "fir": ("fir", "phir"),
    "vapas": ("vapas", "wapas", "vaapas", "waapas"),
    "vajah": ("vajah", "wajah"),
}
_ALIASES = {alias: canonical for canonical, aliases in _SPELLINGS.items() for alias in aliases}


def normalization_rule_based(word: str) -> str:
    """Move one Hindi word toward a standard spelling using hand-written rules only.

    Cap runs of three or more identical letters at two, preserving potentially
    meaningful doubles ("patta", "aam"). A small hand-written lexicon handles
    common vowel/phonetic variants and trailing-vowel elongation, e.g.
    "achhaaa" -> "achha", "bohott" -> "bahut", "phir" -> "fir".
    No global ee/oo, ph/f, or w/v substitution is safe enough for unknown words.

    Only lowercase ASCII letters are supported; mixed case, punctuation, digits,
    and non-ASCII strings are returned unchanged. Accidental non-string inputs
    return the empty string. Uses no data, randomness, or I/O.

    Repetition capping cannot create new runs. Alias resolution happens after
    capping and every canonical spelling is a fixed point, so one pass suffices.

    Args:
        word: one lowercase Hindi token (see README for what it can contain).

    Returns:
        the new lowercase spelling, or `word` unchanged.
    """
    if not isinstance(word, str):
        return ""
    if not _TOKEN.fullmatch(word):
        return word

    capped = _REPETITIONS.sub(r"\1\1", word)
    # Reduce a final doubled vowel only to recognize a known whole-token alias;
    # unknown long vowels (e.g. "davaa") stay intact.
    alias = _TRAILING_VOWELS.sub(r"\1", capped)
    return _ALIASES.get(capped, _ALIASES.get(alias, capped))


if __name__ == "__main__":
    for _w in ["achhaaa", "bohott", "nahee", "kyoon", "pyar", "phir", "wapas", "phool", "nhi2"]:
        print(_w, "->", normalization_rule_based(_w))

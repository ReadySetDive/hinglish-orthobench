"""severity: how far apart two spellings are. Used to match rule-based and attested respellings on
edit severity, and to report severity histograms per test set.

  - pure function, no randomness, no I/O.
  - severity(w, w) == 0; symmetric; case-insensitive.
"""


def levenshtein(a: str, b: str) -> int:
    """Plain Levenshtein edit distance (insert, delete, substitute each cost 1). Owner: Charlie."""
    raise NotImplementedError


def severity(original: str, respelled: str) -> float:
    """Edit severity between two spellings of the same word.

    Start with levenshtein(original, respelled) normalized by len(original). A later version may
    make phonetically equivalent swaps (ph/f, ee/i, w/v, repeated letters) cheaper than arbitrary
    edits; document any such weighting here.

    Example: severity("achha", "acha") -> 0.2
    """
    raise NotImplementedError


if __name__ == "__main__":
    for a, b in [("achha", "acha"), ("bahut", "bohot"), ("nahi", "nahiii"), ("pyaar", "pyar")]:
        print(a, b, levenshtein(a, b), severity(a, b))

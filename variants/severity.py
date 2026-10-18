"""severity: how far apart two spellings of the same word are. @matt.

Why: our rule-based and attested respellings must be compared at matched edit severity (proposal,
"similar edit severity"), and every respelled test set gets a severity histogram. Both need one
agreed number per (original, respelled) pair.

  - pure functions: no randomness, no I/O, no imports beyond the standard library.
  - case-insensitive; severity(w, w) == 0; symmetric in its two arguments.
  - called ~26k times per test set, so a plain O(len(a) * len(b)) dynamic program is fine, but
    nothing slower.
"""


def levenshtein(a: str, b: str) -> int:
    """Edit distance between two strings: minimum number of single-character insertions, deletions
    and substitutions (each cost 1) that turn a into b.

    Standard dynamic program over a (len(a)+1) x (len(b)+1) table; two rows at a time is enough.
    Compare lowercased strings. Examples: ("achha", "acha") -> 1, ("bahut", "bohot") -> 2,
    ("kitten", "sitting") -> 3, ("", "abc") -> 3, ("x", "x") -> 0.
    """
    a, b = a.lower(), b.lower()
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ca != cb))
    return row[-1]


def severity(original: str, respelled: str) -> float:
    """Edit severity of a respelling, as a fraction of the original word's length.

    Version 1: levenshtein(original, respelled) / max(len(original), 1), so "achha" -> "acha" is 0.2
    and "nahi" -> "nahiii" is 0.5. A later version may charge less for phonetically equivalent swaps
    (ph/f, ee/i, w/v, a doubled letter); if you add that, keep the plain version reachable and
    describe the weights here, because the paper has to say exactly what "severity" means.
    """
    return levenshtein(original, respelled) / max(len(original), 1)


if __name__ == "__main__":
    for a, b in [("achha", "acha"), ("bahut", "bohot"), ("nahi", "nahiii"), ("pyaar", "pyar"),
                 ("kitten", "sitting"), ("same", "same")]:
        print(f"{a:8} {b:8} lev={levenshtein(a, b)}  sev={severity(a, b):.2f}")

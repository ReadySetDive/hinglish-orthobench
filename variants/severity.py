"""severity: how far apart two spellings of the same word are. @matt.

Why: rule-based and attested respellings change the same positions, and their edits are compared there, word for
word. Same word on both sides, so plain edit distance is the measure; no length normalization needed.

  - pure functions: no randomness, no I/O, no imports beyond the standard library.
  - case-insensitive; levenshtein(w, w) == 0; symmetric in its two arguments.
  - called ~26k times per test set, so a plain O(len(a) * len(b)) dynamic program is fine, but
    nothing slower.
"""


# TODO: nltk.edit_distance(a, b) is the same function; swap if nltk becomes a dependency anyway.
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


if __name__ == "__main__":
    for a, b in [
        ("achha", "acha"),
        ("bahut", "bohot"),
        ("nahi", "nahiii"),
        ("pyaar", "pyar"),
        ("kitten", "sitting"),
        ("same", "same"),
    ]:
        print(f"{a:8} {b:8} {levenshtein(a, b)}")

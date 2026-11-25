import random
import re
import string

ALPHABET = string.ascii_lowercase
VOWELS = "aeiou"
TOKEN_RE = re.compile(r"[a-z]+")

def _valid(word: str) -> bool:
    return bool(TOKEN_RE.fullmatch(word))


# 1. Random character insertion
def noise_insertion(word: str) -> str:
    if not _valid(word):
        return word

    i = random.randrange(len(word) + 1)
    ch = random.choice(ALPHABET)

    return word[:i] + ch + word[i:]


# 2. Random character deletion
def noise_deletion(word: str) -> str:
    if not _valid(word) or len(word) <= 1:
        return word

    i = random.randrange(len(word))

    return word[:i] + word[i + 1:]


# 3. Random character substitution
def noise_substitution(word: str) -> str:
    if not _valid(word):
        return word

    i = random.randrange(len(word))
    choices = [ch for ch in ALPHABET if ch != word[i]]
    ch = random.choice(choices)

    return word[:i] + ch + word[i + 1:]


# 4. Adjacent character transposition
def noise_transposition(word: str) -> str:
    if not _valid(word):
        return word

    positions = [
        i for i in range(len(word) - 1)
        if word[i] != word[i + 1]
    ]

    if not positions:
        return word

    i = random.choice(positions)

    return word[:i] + word[i + 1] + word[i] + word[i + 2:]

# 5. Internal adjacent transposition
# Preserves the first and last characters.
def noise_internal_swap(word: str) -> str:
    if not _valid(word) or len(word) < 4:
        return word

    positions = [
        i for i in range(1, len(word) - 2)
        if word[i] != word[i + 1]
    ]

    if not positions:
        return word

    i = random.choice(positions)

    return word[:i] + word[i + 1] + word[i] + word[i + 2:]

# 6. Character repetition
def noise_character_repetition(word: str) -> str:
    if not _valid(word):
        return word

    i = random.randrange(len(word))

    return word[:i] + word[i] + word[i:]

# 7. Vowel deletion
def noise_vowel_deletion(word: str) -> str:
    if not _valid(word) or len(word) <= 2:
        return word

    positions = [
        i for i, ch in enumerate(word)
        if ch in VOWELS
    ]

    if len(positions) <= 1:
        return word

    i = random.choice(positions)

    return word[:i] + word[i + 1:]


# 8. Final vowel extension
def noise_final_vowel_extension(word: str) -> str:
    if not _valid(word) or word[-1] not in VOWELS:
        return word

    return word + word[-1]

# 9. Consonant reduction
def noise_consonant_reduction(word: str) -> str:
    if not _valid(word):
        return word

    positions = [
        i for i in range(len(word) - 1)
        if word[i] == word[i + 1]
        and word[i] not in VOWELS
    ]

    if not positions:
        return word

    i = random.choice(positions)

    return word[:i] + word[i + 1:]

_QWERTY_NEIGHBORS = {
    "q": "wa",    "w": "qeas",  "e": "wrsd",  "r": "etdf",
    "t": "ryfg",  "y": "tugh",  "u": "yihj",  "i": "uojk",
    "o": "ipkl",  "p": "ol",
    "a": "qwsz",  "s": "weadzx", "d": "ersfxc", "f": "rtdgcv",
    "g": "tyfhvb", "h": "yugjbn", "j": "uihknm", "k": "iojlm",
    "l": "opk",
    "z": "asx",   "x": "sdzc",  "c": "dfxv",  "v": "fgcb",
    "b": "ghvn",  "n": "hjbm",  "m": "jkn",
}
def noise_keyboard(word: str) -> str:
    """Replace one randomly selected letter with a nearby QWERTY key."""
    if not _valid(word):
        return word

    index = random.randrange(len(word))
    replacement = random.choice(_QWERTY_NEIGHBORS[word[index]])
    return word[:index] + replacement + word[index + 1:]

# All implemented transformation families
_TRANSFORMATIONS = (
    noise_insertion,
    noise_deletion,
    noise_substitution,
    noise_transposition,
    noise_internal_swap,
    noise_character_repetition,
    noise_vowel_deletion,
    noise_final_vowel_extension,
    noise_consonant_reduction,
    noise_keyboard
)

def denormalization_rule_based_union(word: str) -> str:
    """Randomly apply one applicable spelling transformation."""

    if not _valid(word):
        return word

    transformations = list(_TRANSFORMATIONS)
    random.shuffle(transformations)

    for transform in transformations:
        candidate = transform(word)

        if candidate != word:
            return candidate

    return word

if __name__ == "__main__":
    random.seed(42)

    words = ["achha", "bahut", "nahi", "kyun", "pyaar"]

    for transform in _TRANSFORMATIONS:
        print(f"\n{transform.__name__}")

        for word in words:
            print(f"{word:10} -> {transform(word)}")

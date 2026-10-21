"""Contract and conservative spelling rules; no datasets are needed."""

from itertools import product
import string

import pytest

from variants.normalization_rule_based import normalization_rule_based as normalize


@pytest.mark.parametrize("word, expected", [
    ("achhaaa", "achha"), ("acchaaa", "achha"), ("acha", "achha"),
    ("achcha", "achha"), ("bohott", "bahut"), ("bohot", "bahut"),
    ("bahott", "bahut"), ("bahutttt", "bahut"), ("bohut", "bahut"),
    ("nhi", "nahi"), ("nahee", "nahi"), ("nahin", "nahi"),
    ("naheen", "nahi"), ("nahiiii", "nahi"), ("naheeeee", "nahi"),
    ("kyu", "kyun"), ("kyoo", "kyun"), ("kyoon", "kyun"),
    ("kyoun", "kyun"), ("kyon", "kyun"), ("kyuuuu", "kyun"),
    ("pyar", "pyaar"), ("piyaar", "pyaar"), ("piyar", "pyaar"),
    ("pyaaaar", "pyaar"), ("theek", "thik"), ("khoob", "khub"),
    ("door", "dur"), ("phir", "fir"), ("wapas", "vapas"),
    ("waapas", "vapas"), ("wajah", "vajah"),
    ("hmmmmm", "hmm"), ("sunnnna", "sunna"),
    ("davaaaa", "davaa"),  # preserve unknown long vowels
])
def test_known_variants(word, expected):
    assert normalize(word) == expected


UNCHANGED = [
    "nahi", "bahut", "kyun", "pyaar", "achha", "thik", "khub", "dur",
    "fir", "vapas", "vajah", "aam", "raat", "baat", "saal", "kaam",
    "patta", "satta", "pakka", "chhota", "phool", "phal", "phirki",
    "seedha", "neend", "khoon", "dhoop", "school", "week", "wow",
    "namaste", "kitab", "dil", "ghar", "xyz", "zz", "davaa",
    "", *string.ascii_lowercase,
    "123", "nhi2", "2nhi", "kyu.n", "n'hi", "nahi's", "nahi-nahi",
    "achha!", "#nhi", "@nhi", "nhi_", "a/b", "a\\b", "a\x00b",
    "nhi\n", "nhi\t", " nhi", "nhi ", "nhi hai", "NAHI", "Nahee", "A",
    "\U0001f60a", "nahi\U0001f60a", "nah\u00ed", "na\u0301hi", "\u0928\u0939\u0940\u0902",
]


@pytest.mark.parametrize("word", UNCHANGED)
def test_unsupported_and_already_normalized_tokens_are_unchanged(word):
    assert normalize(word) == word


def test_idempotence_across_generated_tokens():
    # Exhaust short strings, then vary every letter run and final vowel in
    # representative aliases, canonical words, and counterexamples.
    tokens = list(UNCHANGED)
    tokens.extend("".join(chars) for size in range(1, 5) for chars in product("aehinopuw", repeat=size))
    for word in ["achha", "acha", "accha", "bohot", "bahut", "nahi", "nhi",
                 "nahee", "kyu", "kyoon", "pyaar", "pyar", "theek", "khoob",
                 "phir", "wapas", "phool", "patta", "davaa"]:
        for i in range(len(word)):
            for count in (2, 3, 4, 8):
                tokens.append(word[:i] + word[i] * count + word[i + 1:])
        tokens.extend(word + vowel * count for vowel in "aeiou" for count in (1, 2, 5))
    for word in tokens:
        result = normalize(word)
        assert isinstance(result, str)
        assert normalize(result) == result, (word, result)
        assert result == word or (result.isascii() and result.islower())


@pytest.mark.parametrize("word", [None, 42, 1.5, [], {}, b"nhi", object()])
def test_accidental_non_string_inputs_still_return_a_string(word):
    assert normalize(word) == ""


def test_calls_are_deterministic_and_have_no_output(capsys, monkeypatch):
    import builtins
    import random

    def forbidden(*args, **kwargs):
        pytest.fail("normalization must not use randomness or files")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(random, "random", forbidden)
    monkeypatch.setattr(random, "choice", forbidden)
    words = ["achhaaa", "bohott", "nahee", "phir", "nhi2"]
    expected = ["achha", "bahut", "nahi", "fir", "nhi2"]
    for _ in range(3):
        assert [normalize(word) for word in words] == expected
    assert capsys.readouterr() == ("", "")

from copy import deepcopy
from unittest.mock import patch

import pytest

from data import load_hinglishnorm, load_sentimix
from data import loaders
from data.schema import Row, Tweet


def test_sentimix_cleans_copies_and_preserves_shape_order_and_metadata():
    raw: list[Tweet] = [
        {"id": "1", "label": "negative", "toks": ["  nahi\t", "e\u0301", "नहीं", ":)"], "tags": ["Hin", "Eng", "Hin", "EMT"]},
        {"id": "2", "label": "positive", "toks": ["bad!!!", "💛", "#mast"], "tags": ["Eng", "EMT", "O"]},
    ]
    original = deepcopy(raw)
    with patch.object(loaders, "load_sentimix_raw", return_value=raw) as fetch:
        actual = load_sentimix("dev")

    fetch.assert_called_once_with("dev")
    assert isinstance(actual, list) and all(isinstance(row, dict) for row in actual)
    assert [row["id"] for row in actual] == ["1", "2"]
    assert [row["label"] for row in actual] == ["negative", "positive"]
    assert actual[0]["toks"] == ["nahi", "é", "नहीं", ":)"]
    assert actual[1]["toks"] == ["bad!!!", "💛", "#mast"]
    assert [row["tags"] for row in actual] == [row["tags"] for row in original]
    assert raw == original
    assert actual is not raw and actual[0] is not raw[0] and actual[0]["tags"] is not raw[0]["tags"]


def test_hinglishnorm_cleans_text_only_and_preserves_order_and_gold_data():
    raw: list[Row] = [
        {"id": 7, "inputText": "  kya\r\nhai  ", "tags": ["Hindi", "Looks Good"], "normalizedText": "क्या hai!"},
        {"id": 8, "inputText": "nhi mat", "tags": ["Hindi", "Hindi"], "normalizedText": "nahi mat"},
    ]
    original = deepcopy(raw)
    with patch.object(loaders, "load_hinglishnorm_raw", return_value=raw) as fetch:
        actual = load_hinglishnorm("train")

    fetch.assert_called_once_with("train")
    assert isinstance(actual, list) and all(isinstance(row, dict) for row in actual)
    assert [row["id"] for row in actual] == [7, 8]
    assert [row["tags"] for row in actual] == [row["tags"] for row in original]
    assert actual[0]["inputText"] == "kya hai"
    assert actual[0]["normalizedText"] == "क्या hai!"
    assert actual[1]["inputText"] == "nhi mat"
    assert raw == original
    assert actual[0]["tags"] is not raw[0]["tags"]


def test_cleaning_is_idempotent_and_preserves_empty_and_whitespace_values():
    row: Tweet = {"id": "x", "label": "neutral", "toks": [" \t", "a\x00b"], "tags": ["O", "Eng"]}
    once = loaders._clean_tweet(row)
    twice = loaders._clean_tweet(once)
    assert once == twice
    assert once["toks"] == ["", "a b"]
    assert row["toks"] == [" \t", "a\x00b"]


def test_hinglishnorm_default_matches_all():
    rows: list[Row] = [{"id": 1, "inputText": "hello", "tags": [], "normalizedText": "hello"}]
    with patch.object(loaders, "load_hinglishnorm_raw", return_value=rows) as fetch:
        default = load_hinglishnorm()
        fetch.assert_called_once_with("all")
        fetch.reset_mock()
        explicit = load_hinglishnorm("all")
        fetch.assert_called_once_with("all")
    assert default == explicit


@pytest.mark.parametrize("split", ["", "validation", "ALL", None])
def test_unsupported_splits_fail_clearly(split):
    with pytest.raises(ValueError, match="unsupported"):
        load_sentimix(split)
    with pytest.raises(ValueError, match="unsupported"):
        load_hinglishnorm(split)


@pytest.mark.parametrize("bad", [None, 3, ["not", "text"]])
def test_non_string_text_fields_fail_clearly(bad):
    with pytest.raises(TypeError, match="text fields must be str"):
        loaders._clean_text(bad)

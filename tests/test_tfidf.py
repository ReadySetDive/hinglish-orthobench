import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from data import LABELS
from models import CharTfidf, WordTfidf
from models import tfidf


TRAIN_TEXTS = [
    "bahut bura 😡", "bilkul bura 😡",
    "khabar aaj 😐", "khabar kal 😐",
    "bahut accha 😊", "bilkul accha 😊",
]
TRAIN_LABELS = [label for label in LABELS for _ in range(2)]
DEV_TEXTS = ["bura zzqzz", "khabar zzqzz", "accha zzqzz"]
DEV_LABELS = list(LABELS)


@pytest.fixture(params=[WordTfidf, CharTfidf])
def model_type(request):
    return request.param


def test_predictions_follow_label_order_and_handle_unseen_or_empty_text(model_type):
    model = model_type()
    assert model.fit(TRAIN_TEXTS, TRAIN_LABELS) is model
    queries = [TRAIN_TEXTS[4], TRAIN_TEXTS[0], TRAIN_TEXTS[2], "zzqzz", "", "   "]
    probabilities = model.predict_proba(queries)
    predictions = model.predict(queries)
    assert predictions[:3] == ["positive", "negative", "neutral"]
    assert isinstance(predictions, list)
    assert probabilities.shape == (len(queries), 3)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert predictions == [LABELS[i] for i in probabilities.argmax(axis=1)]
    assert model.predict([]) == []
    assert model.predict_proba([]).shape == (0, 3)
    assert model.best_c_ == 1.0
    assert model.dev_scores_ == []


def test_dev_selection_keeps_vocabulary_idf_and_classifier_train_only(model_type):
    model = model_type().fit(TRAIN_TEXTS, TRAIN_LABELS, DEV_TEXTS * 5, DEV_LABELS * 5)
    vectorizer = model.pipeline_.named_steps["tfidf"]
    assert not any("q" in feature for feature in vectorizer.vocabulary_)
    reference = clone(model.pipeline_).fit(TRAIN_TEXTS, TRAIN_LABELS)
    assert reference.named_steps["tfidf"].vocabulary_ == vectorizer.vocabulary_
    np.testing.assert_allclose(reference.named_steps["tfidf"].idf_, vectorizer.idf_)
    np.testing.assert_allclose(reference.predict_proba(DEV_TEXTS), model.predict_proba(DEV_TEXTS))
    assert {row["C"] for row in model.dev_scores_} == {0.5, 1.0, 2.0}
    expected = min(model.dev_scores_, key=lambda row: (-row["macro_f1"], row["C"]))
    assert model.best_c_ == expected["C"]


@pytest.mark.parametrize("scores,expected_c", [
    ([0.2, 0.4, 0.8], 2.0),
    ([0.8, 0.8, 0.2], 0.5),
    ([0.2, 0.8, 0.8], 1.0),
])
def test_selects_highest_dev_score_with_smaller_c_on_ties(model_type, monkeypatch, scores, expected_c):
    scores = iter(scores)
    monkeypatch.setattr(tfidf, "f1_score", lambda *args, **kwargs: next(scores))
    model = model_type().fit(TRAIN_TEXTS, TRAIN_LABELS, DEV_TEXTS, DEV_LABELS)
    assert model.best_c_ == expected_c
    assert model.pipeline_.named_steps["clf"].C == expected_c


def test_missing_training_class_keeps_three_probability_columns(model_type):
    texts = TRAIN_TEXTS[:2] + TRAIN_TEXTS[4:]
    labels = TRAIN_LABELS[:2] + TRAIN_LABELS[4:]
    model = model_type().fit(texts, labels)
    probabilities = model.predict_proba(texts)
    assert probabilities.shape == (4, 3)
    np.testing.assert_array_equal(probabilities[:, 1], 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert model.predict(texts) == labels


def test_reproducibility_and_saved_pipeline_round_trip(model_type, tmp_path):
    first = model_type().fit(TRAIN_TEXTS, TRAIN_LABELS, DEV_TEXTS, DEV_LABELS)
    second = model_type().fit(TRAIN_TEXTS, TRAIN_LABELS, DEV_TEXTS, DEV_LABELS)
    assert first.best_c_ == second.best_c_
    np.testing.assert_allclose(first.predict_proba(DEV_TEXTS), second.predict_proba(DEV_TEXTS))
    path = tmp_path / "pipeline.joblib"
    joblib.dump(first.pipeline_, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(first.predict_proba(DEV_TEXTS), restored.predict_proba(DEV_TEXTS))


def test_word_features_preserve_single_characters_punctuation_and_emoji():
    texts = ["a 😊 !", "a 😊 !", "b 😡 ?", "b 😡 ?", "c 😐 .", "c 😐 ."]
    model = WordTfidf().fit(texts, TRAIN_LABELS)
    vocabulary = model.pipeline_.named_steps["tfidf"].vocabulary_
    assert {"a", "😊", "!", "a 😊", "😊 !"}.issubset(vocabulary)


def test_character_features_overlap_for_spelling_variants_without_crossing_words():
    model = CharTfidf().fit(TRAIN_TEXTS, TRAIN_LABELS)
    analyze = model.pipeline_.named_steps["tfidf"].build_analyzer()
    assert {"nah", "ahi"}.issubset(set(analyze("nahi")) & set(analyze("nahii")))
    assert "b c" not in analyze("ab cd")


def test_unfitted_prediction_fails_clearly(model_type):
    for method in ("predict", "predict_proba"):
        with pytest.raises(NotFittedError):
            getattr(model_type(), method)(["accha"])


@pytest.mark.parametrize("texts,labels", [
    ([], []),
    (TRAIN_TEXTS, TRAIN_LABELS[:-1]),
    (TRAIN_TEXTS, ["invalid"] * 6),
    (TRAIN_TEXTS, ["positive"] * 6),
])
def test_invalid_training_data_is_rejected(model_type, texts, labels):
    with pytest.raises(ValueError):
        model_type().fit(texts, labels)


@pytest.mark.parametrize("texts,labels", [
    (DEV_TEXTS, None),
    (None, DEV_LABELS),
    ([], []),
    (DEV_TEXTS, DEV_LABELS[:-1]),
    (DEV_TEXTS, ["invalid"] * 3),
])
def test_invalid_development_data_is_rejected(model_type, texts, labels):
    with pytest.raises(ValueError):
        model_type().fit(TRAIN_TEXTS, TRAIN_LABELS, texts, labels)


def test_metrics_match_hand_calculated_majority_prediction():
    scores = tfidf._metrics(list(LABELS), ["negative"] * 3)
    assert scores["macro_f1"] == pytest.approx(1 / 6)
    assert scores["accuracy"] == pytest.approx(1 / 3)
    assert scores["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [1, 0, 0]]


def test_training_entrypoint_loads_only_train_dev_and_writes_aligned_outputs(monkeypatch, tmp_path, capsys):
    calls = []

    def load(split):
        calls.append(split)
        assert split in ("train", "dev")
        texts, labels = (TRAIN_TEXTS, TRAIN_LABELS) if split == "train" else (DEV_TEXTS, DEV_LABELS)
        return [{"id": f"{split}-{i}", "toks": text.split(), "label": label}
                for i, (text, label) in enumerate(zip(texts, labels))]

    monkeypatch.setattr(tfidf, "load_sentimix", load)
    tfidf.main(["--output-dir", str(tmp_path)])
    assert calls == ["train", "dev"]
    report = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert report["train_size"] == 6 and report["dev_size"] == 3
    assert report["label_order"] == list(LABELS)
    for name in ("wordtfidf", "chartfidf"):
        rows = [json.loads(line) for line in (tmp_path / f"{name}-dev.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["id"] for row in rows] == [f"dev-{i}" for i in range(3)]
        assert [row["gold"] for row in rows] == DEV_LABELS
        restored = joblib.load(tmp_path / f"{name}.joblib")
        np.testing.assert_allclose([row["probabilities"] for row in rows], restored.predict_proba(DEV_TEXTS))
        assert report["models"][name]["macro_f1"] == pytest.approx(1.0)
    assert "dev macro-F1" in capsys.readouterr().out


def test_package_exports_and_module_entrypoint_do_not_import_transformers():
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; from models import WordTfidf, CharTfidf; "
        "assert WordTfidf.__module__ == 'models.tfidf'; "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, "-m", "models.tfidf", "--help"],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout
    assert "RuntimeWarning" not in result.stderr

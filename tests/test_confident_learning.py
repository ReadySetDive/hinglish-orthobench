"""harness/confident_learning.py on a hand-worked toy and on a round with a stub model; no datasets. @matt."""

import numpy as np

from data import LABELS
from harness.confident_learning import FOLDS, confident_learning, label_issues


# Twelve tweets, four per given label, columns in LABELS order. The last of each block reads as another class, and
# tweet 10 fits none. Tweet 12 stands in for an ignored tweet, so it is left out of LEARN_FROM; taking part, it would
# lower the negative threshold to .44 and be flagged.
PROBS = np.array([
    [0.8, 0.1, 0.1],   # 0   given negative
    [0.7, 0.2, 0.1],   # 1
    [0.6, 0.3, 0.1],   # 2
    [0.1, 0.2, 0.7],   # 3   reads positive
    [0.1, 0.8, 0.1],   # 4   given neutral
    [0.2, 0.7, 0.1],   # 5
    [0.3, 0.6, 0.1],   # 6
    [0.7, 0.1, 0.2],   # 7   reads negative
    [0.1, 0.1, 0.8],   # 8   given positive
    [0.1, 0.2, 0.7],   # 9
    [0.4, 0.3, 0.3],   # 10  fits no class
    [0.2, 0.6, 0.2],   # 11  reads neutral
    [0.0, 0.0, 1.0],   # 12  given negative, ignored
])
GIVEN = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0])
LEARN_FROM = np.arange(12)


def test_hand_worked_toy_gives_every_phase_exactly():
    flagged, thresholds, confident_joint, joint = label_issues(PROBS, GIVEN, LEARN_FROM)
    # t_j, column j's mean over the tweets given j: (.8+.7+.6+.1)/4, (.8+.7+.6+.1)/4, (.8+.7+.3+.2)/4
    np.testing.assert_allclose(thresholds, [0.55, 0.55, 0.5])
    # Each tweet clears at most one threshold, its guessed true label: tweets 3, 7 and 11 clear another class's
    # (.7 >= .5, .7 >= .55, .6 >= .55), the rest their own, and tweet 10 none, so row 2 counts only 3 tweets
    np.testing.assert_array_equal(confident_joint, [[3, 0, 1], [1, 3, 0], [0, 1, 2]])
    # Each row rescaled to its 4 given tweets (row 2 by 4/3), then divided by all 12
    np.testing.assert_allclose(joint, np.array([[3, 0, 1], [1, 3, 0], [0, 4 / 3, 8 / 3]]) / 12)
    # 12·Q̂'s nonzero off-diagonal cells are 1 (negative→positive), 1 (neutral→negative) and 4/3 (positive→neutral),
    # each rounding to one tweet. Largest margins: tweet 3 (p_positive - p_negative = .6), tweet 7 (p_negative -
    # p_neutral = .6), tweet 11 (p_neutral - p_positive = .4, ahead of tweet 10's 0)
    np.testing.assert_array_equal(flagged, [3, 7, 11])


def test_a_tweet_clearing_two_thresholds_counts_toward_the_likelier_of_those_two():
    probs = np.array([
        [0.30, 0.32, 0.38],   # given negative: clears negative and neutral, not positive
        [0.26, 0.64, 0.10],   # given negative: clears neutral only
        [0.50, 0.20, 0.30],   # given neutral
        [0.20, 0.40, 0.40],   # given neutral
        [0.05, 0.05, 0.90],   # given positive
        [0.10, 0.10, 0.80],   # given positive
    ])
    _, thresholds, confident_joint, _ = label_issues(probs, np.array([0, 0, 1, 1, 2, 2]), np.arange(6))
    np.testing.assert_allclose(thresholds, [0.28, 0.30, 0.85])
    # Tweet 0 counts under neutral, the likelier of the two classes it cleared; an argmax over all classes
    # (Algorithm 1, cleanlab) would count it under positive, a class whose threshold it did not clear
    np.testing.assert_array_equal(confident_joint[0], [0, 2, 0])


WORD_PROBS = {"bura": [0.8, 0.1, 0.1], "khabar": [0.1, 0.8, 0.1], "accha": [0.1, 0.1, 0.8]}
# Ten tweets per given label, the tenth reading as another class, plus negative-10, which reads like negative-9.
# Each tweet's second token is its id, so WordLookup's recorded texts name the tweets a model saw.
TWEETS = [
    {"id": f"{label}-{k}", "label": label, "toks": [word, f"{label}-{k}"]}
    for label, words in [
        ("negative", ["bura"] * 9 + ["accha", "accha"]),
        ("neutral", ["khabar"] * 9 + ["bura"]),
        ("positive", ["accha"] * 9 + ["khabar"]),
    ]
    for k, word in enumerate(words)
]
IGNORED = {"negative-10"}
TWINS = ["neutral-0", "neutral-1", "neutral-2"]


class WordLookup:
    """A Classifier stand-in: a tweet's probabilities come from its first word. Remembers what it saw."""

    def fit(self, texts, labels):
        self.fit_on = texts
        return self

    def predict_proba(self, texts):
        self.predicted_on = texts
        return np.array([WORD_PROBS[text.split()[0]] for text in texts])


def test_round_trains_on_learn_from_only_keeps_twins_in_one_fold_and_refits_without_flags():
    made = []

    def make_model(seed):
        made.append(WordLookup())
        return made[-1]

    result = confident_learning(TWEETS, IGNORED, make_model, 0, {twin: "twins" for twin in TWINS})
    assert result.flagged == ["negative-9", "neutral-9", "positive-9"]   # not negative-10, which is ignored
    assert result.probs.shape == (len(TWEETS), len(LABELS))
    np.testing.assert_allclose(result.probs.sum(axis=1), 1)   # every tweet was predicted, the ignored one too
    np.testing.assert_allclose(result.thresholds, 0.73)   # .673 for negative if negative-10 took part
    assert result.confident_joint.shape == result.joint.shape == (3, 3)

    *fold_models, final = made
    assert len(fold_models) == FOLDS and result.model is final
    for model in fold_models:
        trained = {text.split()[1] for text in model.fit_on}
        predicted = {text.split()[1] for text in model.predicted_on}
        assert trained == {tweet["id"] for tweet in TWEETS} - predicted - IGNORED
        assert set(TWINS) <= predicted or predicted.isdisjoint(TWINS)
    dropped = IGNORED | set(result.flagged)
    assert final.fit_on == [" ".join(tweet["toks"]) for tweet in TWEETS if tweet["id"] not in dropped]

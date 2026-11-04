"""One round of confident learning: flag the train tweets whose given label is likely wrong, refit without them. @matt.

confident_learning(tweets, ignored, make_model, seeds) -> Round, in the paper's order:
  twins                nearly verbatim tweets, found by their text, so they can share a fold (ours, not the paper's)
  out-of-fold          probabilities from FOLDS fold models per seed, each predicting only tweets it never trained on,
                       averaged over seeds (Sec. 3)
  thresholds           t_j, the mean probability of class j over the tweets given j, their self-confidence (Eq. 2)
  confident joint      C, tweets counted by given label and guessed true label (Eq. 1)
  calibrated joint     Q̂, C rescaled into a joint distribution of given and true labels (Eq. 3)
  prune by noise rate  flag the n·Q̂[i][j] tweets given i that look most like j, per off-diagonal cell (PBNR, Sec. 3.2)
  refit                one model, seed seeds[0], on the tweets neither ignored nor flagged (unweighted; see refit)
Ignored tweets (flagged by an earlier round or by hand) get probabilities, so a reader can see what the new fold models
predict for them, but take no other part; n counts the rest. The dev set never enters, so it fairly measures a round.

Northcutt, Jiang & Chuang (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. Journal of Artificial
Intelligence Research 70:1373-1411; arXiv 1911.00068. Equation numbers are the JAIR version's.
"""

from itertools import takewhile
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data import LABELS, Tweet

if TYPE_CHECKING:
    from models import Classifier   # for type hints only: models/_base.py imports torch, which this module never needs

FOLDS = 5   # as in the paper's text experiment (Sec. 5.3); its image experiments use 4 folds (Sec. 3.2)


# harness/run.py's two, repeated rather than imported: importing harness.run loads torch for its encoders
def texts(tweets): return [" ".join(tweet["toks"]) for tweet in tweets]
def labels(tweets): return [tweet["label"] for tweet in tweets]


def twins(tweets: list[Tweet]) -> list[str]:
    """Each tweet's group key: its words lowercased, without the RT marker, handles or link, keeping only letters,
    digits and single spaces. Tweets that share a key are nearly verbatim twins."""
    # SentiMix's near copies are retweets and copies that differ in the handle, the RT marker, the link, punctuation
    # and case, so those are set aside; this reproduces the first-round audit's groups. SentiMix tokenizes "@user" as
    # "@" "user" and a link as "https // t . co / ..." at the tweet's end, so a handle is the word after "@" and a
    # link runs from "https" on. A tweet with nothing left (only handles, a link, emoji) is no one's twin.
    keys = []
    for tweet in tweets:
        words = list(takewhile(lambda word: word not in ("http", "https"), (tok.lower() for tok in tweet["toks"])))
        words = [word for before, word in zip(["", *words], words) if word not in ("rt", "@") and before != "@"]
        text = "".join(char for char in " ".join(words) if char.isalnum() or char == " ")
        keys.append(" ".join(text.split()) or tweet["id"])
    return keys


def out_of_fold_probabilities(tweets, learn_from, make_model, seed):
    """Each tweet's class probabilities, columns in LABELS order, from a fold model that never trained on it."""
    # A model that trained on a tweet, or on its nearly verbatim twin, has learned that tweet's given label and repeats
    # it back, wrong or not, so twins share a fold. Only learn_from tweets are fit on: ignored labels are distrusted.
    # Folds are stratified by given label so each fold model learns every class in its usual share.
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(tweets, labels(tweets), twins(tweets))
    probs = np.zeros((len(tweets), len(LABELS)))
    for training_folds, held_out in folds:
        training = [tweets[i] for i in np.intersect1d(training_folds, learn_from)]
        model = make_model(seed).fit(texts(training), labels(training))
        probs[held_out] = model.predict_proba(texts([tweets[i] for i in held_out]))
    return probs


def label_issues(probs: np.ndarray, given: np.ndarray, learn_from: np.ndarray):
    """Flagged tweets (ascending indices into probs), thresholds, confident joint and calibrated joint. probs are
    out-of-fold; given holds each tweet's given label (the paper's ỹ) as a column index; learn_from, the indices of the
    tweets to learn from. In both joints, rows are given labels and columns guessed true labels."""
    probs, given = probs[learn_from], given[learn_from]   # from here on only the learn_from tweets; n is their number
    classes = range(probs.shape[1])

    # Eq. 2: thresholds[j] is t_j, the mean self-confidence (probability of the given label) of tweets given label j.
    # Overconfident classes get higher thresholds and under-predicted ones lower, so true labels are not guessed toward
    # over-predicted classes as by argmax. With this threshold the paper proves C finds every wrong label when the
    # noise depends only on the class and the model's errors are bounded (Sec. 4); real data only approaches that.
    thresholds = np.array([probs[given == j, j].mean() for j in classes])

    # Eq. 1: confident_joint[i][j] is C[i][j], the number of tweets given label i that clear class j's threshold and
    # whose guessed true label (y*) is j. Near-uniform tweets clear no threshold and count nowhere. Only whether a
    # probability clears its threshold matters, not its exact value, which keeps C robust to miscalibration.
    clears = probs >= thresholds
    # The guess is the likeliest of the cleared classes, as Eq. 1 writes it, so a tweet counts only toward a class whose
    # threshold it cleared. The paper's prose (Sec. 3.1), its Algorithm 1 (Appendix B) and cleanlab take the likeliest
    # of all classes, which can count a tweet toward a class it did not clear. The two differ only for a tweet that
    # clears two thresholds, impossible when every pair of thresholds sums above 1, since its probabilities sum to 1.
    guessed_true = np.where(clears, probs, -np.inf).argmax(axis=1)
    # Eq. 1's conditions term by term; clears[:, j] keeps out tweets that clear nothing (argmax over all -inf is 0).
    confident_joint = np.array([[np.sum((given == i) & clears[:, j] & (guessed_true == j)) for j in classes]
                                for i in classes])

    # Eq. 3: joint is Q̂, C with each row rescaled to the number of tweets given that label, then divided by the
    # total. C counts only tweets that cleared a threshold, so its rows undercount. Calibrated, row i sums to the share
    # of tweets given label i and the whole to 1, so n·Q̂[i][j] estimates how many tweets are given i but belong to j.
    label_counts = np.bincount(given, minlength=len(classes))
    calibrated_counts = confident_joint / confident_joint.sum(axis=1, keepdims=True) * label_counts[:, None]
    joint = calibrated_counts / calibrated_counts.sum()

    # Prune by noise rate (PBNR, Sec. 3.2): in each off-diagonal cell (i, j), flag the n·Q̂[i][j] tweets given i with
    # the largest margin p_j - p_i. The paper's default is its method 2, flagging C's off-diagonal tweets; PBNR is
    # cleanlab's default and this project's earlier rounds used it, so flags stay comparable across rounds. Our reading:
    # tying each flag to one wrong-label cell takes tweets that look like another class, where prune by class (PBC),
    # ranking by self-confidence alone, also takes ambiguous ones. The paper leaves rounding n·Q̂ open; it is rounded to
    # whole tweets. cleanlab rounds each row so it keeps its total, and unflags tweets whose likeliest class is their
    # given label; neither is in the paper, so both are left out and flags can differ.
    n_to_flag = (len(given) * joint).round().astype(int)
    flagged = np.zeros(len(given), dtype=bool)
    for i in classes:
        tweets_given_i = np.flatnonzero(given == i)
        for j in classes:
            if j != i:
                margin = probs[tweets_given_i, j] - probs[tweets_given_i, i]
                largest_margin_first = tweets_given_i[np.argsort(-margin)]   # cleanlab's sort, so ties break alike
                flagged[largest_margin_first[:n_to_flag[i, j]]] = True
    return learn_from[flagged], thresholds, confident_joint, joint


class Round(NamedTuple):
    """One round's outcome; 1 - trace(joint) estimates the noise rate, the share of tweets with a wrong given label."""
    probs: np.ndarray             # out-of-fold, averaged over seeds, len(tweets) x len(LABELS), ignored tweets included
    thresholds: np.ndarray        # t_j per class (Eq. 2)
    confident_joint: np.ndarray   # C, tweet counts (Eq. 1)
    joint: np.ndarray             # Q̂, sums to 1 (Eq. 3)
    flagged: list[str]            # ids flagged this round, in tweets order; the next round ignores these too
    model: "Classifier"           # fit on tweets minus ignored minus flagged


def confident_learning(
    tweets: list[Tweet],
    ignored: set[str],
    make_model: Callable[[int], "Classifier"],
    seeds: list[int],
) -> Round:
    """One round over tweets, e.g. a treated train folder's tweets.json. ignored: ids already dropped. make_model:
    shaped like harness.run.MODELS[name], called with each seed for that seed's fold models and with seeds[0] for the
    final one. Twins only set folds; flags stay per tweet, so a flagged tweet's twins are not dropped with it."""
    learn_from = np.flatnonzero([tweet["id"] not in ignored for tweet in tweets])
    # The thresholds and the joint are averages over thousands of tweets and hardly move between seeds, but the
    # per-tweet probabilities near each cell's cutoff do; averaging them over seeds is what steadies the flags.
    probs = np.mean([out_of_fold_probabilities(tweets, learn_from, make_model, seed) for seed in seeds], axis=0)
    given = np.array([LABELS.index(tweet["label"]) for tweet in tweets])
    flagged, thresholds, confident_joint, joint = label_issues(probs, given, learn_from)
    kept = [tweets[i] for i in np.setdiff1d(learn_from, flagged)]
    # The paper refits with class i's loss weighted by Q̂_{y*}[i] / Q̂[i][i] (column sum over diagonal cell), giving
    # back what pruning took (Sec. 3.2), but leaves training open; Classifier.fit takes no weights, so none are used.
    model = make_model(seeds[0]).fit(texts(kept), labels(kept))
    return Round(probs, thresholds, confident_joint, joint, [tweets[i]["id"] for i in flagged], model)

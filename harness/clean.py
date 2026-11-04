"""python -m harness.clean --model hingmmbert --seeds 3: rounds of confident learning, for as long as they help. @matt.

Round k flags the train tweets whose given label is likely wrong (harness/confident_learning.py), on top of every
tweet flagged before it, then trains the model without all of them, one run per seed. A round is kept when its mean
dev macro-F1 beats the best so far, original-data training (round 0) included, and the loop stops at the first round
that does not. The dev set is the stopping yardstick and the only place model selection happens; no test set is read
here, or even scored.

results/flags/{model}/round{k}.json          the train tweet ids flagged through round k; round0.json lists none
results/flags/{model}/round{k}-summary.json  round k's newly flagged count, thresholds, joint and noise rate
results/flags/{model}/final.json             the last kept round's ids, which python -m harness --flags trains without
Each round's runs land in results/runs/{model}-train-none-s{seed}-round{k}/.
"""

import argparse
import itertools
import json

import numpy as np

from harness.cache import ROOT
from harness.confident_learning import confident_learning
from harness.run import MODELS, run, treated
from harness.treat import treat

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
parser.add_argument("--seeds", type=int, default=1)
args = parser.parse_args()
seeds = list(range(args.seeds))
flags_folder = ROOT / "results/flags" / args.model
flags_folder.mkdir(parents=True, exist_ok=True)


def dev_scores(flags) -> list[float]:
    """The dev macro-F1 of one run per seed, trained on the original train tweets minus those flags lists."""
    folders = [run(args.model, seed, treat("train", "none", seed), treat("dev", "none", seed), {}, flags)
               for seed in seeds]
    return [json.loads((folder / "scores.json").read_text())["dev"] for folder in folders]


def by_seed(scores): return " ".join(f"{score:.4f}" for score in scores) + f" by seed, mean {np.mean(scores):.4f}"


tweets = treated(treat("train", "none", 0))
# Round 0 flags nothing, yet gets a flags file: a run without one would share its folder with the benchmark's run of
# the same model, which also scores the test sets, and each would overwrite the other.
(flags_folder / "round0.json").write_text("[]")
scores = dev_scores(flags_folder / "round0.json")
print(f"round 0, original-data training: dev macro-F1 {by_seed(scores)}")
ignored, best, kept_round = set(), np.mean(scores), 0
for k in itertools.count(1):
    round_file, summary_file = flags_folder / f"round{k}.json", flags_folder / f"round{k}-summary.json"
    # A round on disk is read back, not redone, so a loop that crashed resumes where it stopped; the round file is
    # written after its summary, so its being there means the round finished. The files do not record the seeds:
    # delete the folder to start over with others.
    if not round_file.exists():
        this_round = confident_learning(tweets, ignored, MODELS[args.model], seeds)
        summary_file.write_text(json.dumps({
            "newly_flagged": len(this_round.flagged),
            "thresholds": this_round.thresholds.tolist(),
            "joint": this_round.joint.tolist(),
            "noise_rate": 1 - np.trace(this_round.joint),
        }))
        round_file.write_text(json.dumps(sorted(ignored | set(this_round.flagged))))
    candidate = set(json.loads(round_file.read_text()))
    noise_rate = json.loads(summary_file.read_text())["noise_rate"]
    scores = dev_scores(round_file)
    print(f"round {k}: {len(candidate)} tweets flagged so far, noise rate {noise_rate:.3f}, "
          f"dev macro-F1 {by_seed(scores)}")
    # A round that is not kept leaves ignored as it was, so the next round would flag the same tweets again with the
    # same seeds: nothing is left to try. A tie is not kept either, since leaving tweets out should buy something.
    if np.mean(scores) <= best:
        break
    ignored, best, kept_round = candidate, np.mean(scores), k

(flags_folder / "final.json").write_text(json.dumps(sorted(ignored)))
print(f"round {kept_round} won: final.json lists its {len(ignored)} flagged tweets" if kept_round
      else "no round beat original-data training: final.json lists no tweets")

"""python -m harness [--models ...] [--treatments ...] [--seeds N] [--flags]: the benchmark, then its report. @matt.

Every step is cached under results/, so a rerun only redoes what changed. A variant or model that is still a stub
fails loudly; pick around it with --treatments and --models. --flags trains each model without the train tweets
python -m harness.clean flagged for it, listed in results/flags/{model}/final.json.
"""

import argparse

from harness.cache import ROOT
from harness.report import report
from harness.run import MODELS, TEST_SEED, run
from harness.treat import TRAIN_TREATMENTS, TREATMENTS, treat

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
parser.add_argument("--treatments", nargs="+", default=list(TRAIN_TREATMENTS), choices=list(TRAIN_TREATMENTS))
parser.add_argument("--seeds", type=int, default=1)
parser.add_argument("--flags", action="store_true")
args = parser.parse_args()

tests = {treatment: treat("test", treatment, TEST_SEED) for treatment in args.treatments if treatment in TREATMENTS}
runs = {}
for seed in range(args.seeds):
    for treatment in args.treatments:
        train, dev = treat("train", treatment, seed), treat("dev", treatment, seed)
        for model in args.models:
            flags = ROOT / f"results/flags/{model}/final.json" if args.flags else None
            runs[model, treatment, seed] = run(model, seed, train, dev, tests, flags)
report(runs, tests)

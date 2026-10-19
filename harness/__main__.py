"""python -m harness [--models ...] [--treatments ...] [--seeds N]: the whole benchmark, then the report. @matt.

Every step is cached under results/, so a rerun only redoes what changed. A treatment whose variant is still
NotImplemented is skipped with a line saying so, as is a model; everything else fails loudly.
"""

import argparse

from harness.report import report
from harness.run import MODELS, TEST_SEED, run
from harness.treat import TREATMENTS, treat

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
parser.add_argument("--treatments", nargs="+", default=list(TREATMENTS), choices=list(TREATMENTS))
parser.add_argument("--seeds", type=int, default=3)
args = parser.parse_args()

tests = {}
for treatment in args.treatments:
    try:
        tests[treatment] = treat("test", treatment, TEST_SEED)
    except NotImplementedError:
        print(f"skipping {treatment}: variant not implemented")

runs = []
for seed in range(args.seeds):
    for treatment in tests:
        train, dev = treat("train", treatment, seed), treat("dev", treatment, seed)
        for model in list(args.models):
            try:
                runs.append(run(model, seed, train, dev, tests))
            except NotImplementedError:
                print(f"skipping {model}: not implemented")
                args.models.remove(model)

report(runs, tests)

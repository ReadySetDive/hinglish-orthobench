"""The paper's numbers. @matt.

Per model, a train x test grid of macro-F1 (mean ± sd over seeds) with its dev column; then per test treatment how
many tokens moved and by how many letters (variants/severity.py). Reads only the folders it is handed, so partial
runs report too.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import load_sentimix
from harness.run import treated
from harness.treat import TRAIN_TREATMENTS, TREATMENTS
from variants.severity import levenshtein

SHORT = {
    "none": "none",
    "none_duplicated": "none-dup",
    "normalization_rule_based": "norm-rule",
    "normalization_natural_lang": "norm-att",
    "denormalization_rule_based": "denorm-rule",
    "denormalization_natural_lang": "denorm-att",
}


def report(runs: dict[tuple[str, str, int], Path], tests: dict[str, Path]) -> None:
    f1 = defaultdict(list)   # (model, train treatment, scored set) -> one macro-F1 per seed
    for (model, train, _), folder in runs.items():
        for scored_set, score in json.loads((folder / "scores.json").read_text()).items():
            f1[model, train, scored_set].append(score)

    columns = {"dev": "dev", **{f"test-{treatment}": SHORT[treatment] for treatment in TREATMENTS}}
    for model in sorted({model for model, _, _ in f1}):
        print(f"\n{model:27}" + "".join(f"{header:>12}" for header in columns.values()))
        for train in TRAIN_TREATMENTS:
            cells = [f1.get((model, train, scored_set)) for scored_set in columns]
            if any(cells):
                row = [f"{np.mean(c):.3f}±{np.std(c):.3f}" if c else "" for c in cells]
                print(f"  train {SHORT[train]:20}" + "".join(f"{cell:>12}" for cell in row))

    published = load_sentimix("test")
    for treatment, folder in tests.items():
        if treatment != "none":
            changed = [(before, after)
                       for original, respelled in zip(published, treated(folder))
                       for before, after in zip(original["toks"], respelled["toks"])
                       if before != after]
            share = len(changed) / sum(len(tweet["toks"]) for tweet in published)
            mean_distance = np.mean([levenshtein(before, after) for before, after in changed])
            print(f"\ntest {SHORT[treatment]}: {share:.1%} of tokens changed, mean edit distance {mean_distance:.2f}")

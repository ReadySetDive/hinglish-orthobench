"""The paper's numbers. @matt.

Per model, a train x test grid of macro-F1 (mean ± sd over seeds) with its dev column; then per test treatment how
many tokens moved and how far (variants/severity.py). Reads only the folders it is handed, so partial runs still report.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from harness.run import tweets
from harness.treat import TREATMENTS
from variants.severity import severity

SHORT = {
    "none": "none",
    "normalization_rule_based": "norm-rule",
    "normalization_natural_lang": "norm-att",
    "denormalization_rule_based": "denorm-rule",
    "denormalization_natural_lang": "denorm-att",
}


def report(runs: list[Path], tests: dict[str, Path]) -> None:
    f1 = defaultdict(list)   # (model, train, set) -> one macro-F1 per seed
    for folder in runs:
        model, _, train, _ = folder.name.split("-")
        for name, score in json.loads((folder / "scores.json").read_text()).items():
            f1[model, train, name].append(score)

    columns = [("dev", "dev")] + [(SHORT[t], f"test-{t}") for t in TREATMENTS]
    for model in sorted({model for model, _, _ in f1}):
        print(f"\n{model:27}" + "".join(f"{header:>12}" for header, _ in columns))
        for train in TREATMENTS:
            cells = [f1.get((model, train, name)) for _, name in columns]
            if any(cells):
                row = (f"{np.mean(c):.3f}±{np.std(c):.3f}".rjust(12) if c else " " * 12 for c in cells)
                print(f"  train {SHORT[train]:20}" + "".join(row))

    original = tweets(tests["none"])
    for t, folder in tests.items():
        if t != "none":
            pairs = [(a, b) for o, r in zip(original, tweets(folder)) for a, b in zip(o["toks"], r["toks"]) if a != b]
            share = len(pairs) / sum(len(o["toks"]) for o in original)
            mean = np.mean([severity(a, b) for a, b in pairs])
            print(f"\ntest {SHORT[t]}: {share:.1%} of tokens changed, mean severity {mean:.2f}")

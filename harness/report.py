"""The paper's numbers, from results/. @matt.

Per model, a train x test grid of macro-F1 (mean ± sd over seeds) with its dev column; then per test treatment how
many tokens moved and how far (variants/severity.py). Reads only what exists, so partial runs still report.
"""

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from data import LABELS
from harness.cache import ROOT
from harness.run import TEST_SEED, labels, treated
from harness.treat import TREATMENTS
from variants.severity import severity

SHORT = {
    "none": "none",
    "normalization_rule_based": "norm-rule",
    "normalization_natural_lang": "norm-att",
    "denormalization_rule_based": "denorm-rule",
    "denormalization_natural_lang": "denorm-att",
}


def report() -> None:
    f1 = defaultdict(list)   # (model, train, set) -> one macro-F1 per seed
    for probs_file in sorted((ROOT / "results/runs").glob("*/probs.json")):
        model, train, seed = probs_file.parent.name.split("-")
        for name, probs in json.loads(probs_file.read_text()).items():
            gold = labels(treated("dev", train, seed[1:]) if name == "dev" else treated("test", name[5:], TEST_SEED))
            pred = [LABELS[i] for i in np.argmax(probs, axis=1)]
            f1[model, train, name].append(f1_score(gold, pred, average="macro"))

    columns = [("dev", "dev")] + [(SHORT[t], f"test-{t}") for t in TREATMENTS]
    for model in sorted({model for model, _, _ in f1}):
        print(f"\n{model:27}" + "".join(f"{header:>12}" for header, _ in columns))
        for train in TREATMENTS:
            cells = [f1.get((model, train, name)) for _, name in columns]
            if any(cells):
                row = (f"{np.mean(c):.3f}±{np.std(c):.3f}".rjust(12) if c else " " * 12 for c in cells)
                print(f"  train {SHORT[train]:20}" + "".join(row))

    original = treated("test", "none", TEST_SEED)
    for t in TREATMENTS[1:]:
        if respelled := treated("test", t, TEST_SEED):
            pairs = [(a, b) for o, r in zip(original, respelled) for a, b in zip(o["toks"], r["toks"]) if a != b]
            share = len(pairs) / sum(len(o["toks"]) for o in original)
            mean = np.mean([severity(a, b) for a, b in pairs])
            print(f"\ntest {SHORT[t]}: {share:.1%} of tokens changed, mean severity {mean:.2f}")


if __name__ == "__main__":
    report()

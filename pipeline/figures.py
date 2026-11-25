"""The H1 and H2 figures, from the tables of pipeline.tables, none-train runs.

H1  x: the kinds of change ordered by noise level (macro-F1 lost, mean over the models), y: macro-F1 lost to one swap
    (points, mean over seeds), one line per model
H2  one panel per model, x: edit distance, y: LDR (pooled over swaps and seeds), natural against each rule-based
    function, at the edit distances that have rule-based swaps: H2 compares within the same edit distance, and each
    function makes one edit (distance 1, or 2 for a transposition)

Reads   results/pipeline/pipeline.duckdb
Writes  results/pipeline/figures/h1_loss_by_kind.png, h2_ldr_by_edit_distance.png

  uv run python -m pipeline.figures
"""

import os

import duckdb
import matplotlib.pyplot as plt

MODELS = ["word TF-IDF",
          "character TF-IDF",
          "mmBERT-base",
          "HingMBERT 1B",
          "HingMBERT 2B",
          "HingRoBERTa"]

database = duckdb.connect("results/pipeline/pipeline.duckdb", read_only=True)
os.makedirs("results/pipeline/figures", exist_ok=True)

h1 = database.execute("SELECT model, kind, points_lost FROM h1_loss_by_kind ORDER BY noise_level").fetchall()
kinds = list(dict.fromkeys(kind for _, kind, _ in h1))
figure, axes = plt.subplots(figsize=(11, 5))
for model in [model for model in MODELS if any(row[0] == model for row in h1)]:
    lost = {kind: points for row_model, kind, points in h1 if row_model == model}
    axes.plot(kinds, [lost[kind] for kind in kinds], marker="o", label=model)
axes.set_xlabel("kind of change, gentlest to harshest")
axes.set_ylabel("macro-F1 lost to one swap\n(points, mean over seeds)")
plt.setp(axes.get_xticklabels(), rotation=45, ha="right")
axes.legend()
figure.tight_layout()
figure.savefig("results/pipeline/figures/h1_loss_by_kind.png", dpi=150)

h2 = database.execute("""
    SELECT model, kind, edit_distance, ldr FROM h2_by_edit_distance
    WHERE edit_distance IN (SELECT edit_distance FROM h2_by_edit_distance WHERE kind LIKE 'noise_%')
    ORDER BY edit_distance""").fetchall()
models = [model for model in MODELS if any(row[0] == model for row in h2)]
figure, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5), sharey=True, squeeze=False)
for panel, model in zip(axes[0], models):
    for kind in sorted({kind for row_model, kind, _, _ in h2 if row_model == model}):
        points = [(distance, ldr) for row_model, row_kind, distance, ldr in h2 if row_model == model and row_kind == kind]
        if kind == "natural":
            panel.plot(*zip(*points), marker="o", color="black", linewidth=2.5, label=kind, zorder=3)
        else:
            panel.plot(*zip(*points), marker="o", linewidth=1, alpha=0.8, label=kind)
    panel.set_title(model)
    panel.set_xlabel("edit distance")
    panel.set_xticks(sorted({distance for _, _, distance, _ in h2}))
axes[0][0].set_ylabel("LDR (pooled over swaps and seeds)")
axes[0][-1].legend(fontsize="small")
figure.tight_layout()
figure.savefig("results/pipeline/figures/h2_ldr_by_edit_distance.png", dpi=150)

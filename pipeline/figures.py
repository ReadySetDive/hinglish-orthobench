"""The H1, H2 and H5 figures, from the tables of pipeline.tables, none-train runs.

H1  x: the kinds of change ordered by noise level (macro-F1 lost, mean over the models), y: macro-F1 lost to one swap
    (points, mean over seeds), one line per model
H2  one panel per model, x: edit distance, y: LDR (pooled over swaps and seeds), natural against each rule-based
    function, at the edit distances that have rule-based swaps: H2 compares within the same edit distance, and each
    function makes one edit (distance 1, or 2 for a transposition)
H5  x: layer (the embedding, 1 to 22, the final normalization), y: the word-state cosine between the original tweet and
    its swap, mean over a slot's swaps of the kind group, then seeds, then slots; one line per model, the band from its
    lowest to its highest seed; in the two word-state cosine figures by kind group, dotted lines at the mean plus and
    minus one SD over slots. One panel per kind group:
        h5_word_cosine_by_kind           natural, rule-based, random letters
        h5_share_of_random_letters       natural and rule-based, as a share of random letters at the same slot
        h5_natural_by_commonness         natural, to a more common, an as common and a rarer spelling in the raft
        h5_tweet_cosine_by_kind          as the first, with the tweet-state cosine
        h5_slot_TWEETID_WORD             as the first, at one slot: the running example and the four other slots with the
                                         lowest tweet ids that have all three kind groups

Reads   results/pipeline/pipeline.duckdb
Writes  results/pipeline/figures/h1_loss_by_kind.png, h2_ldr_by_edit_distance.png, h5_*.png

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


def draw_layers(rows, kind_groups, ylabel, file_name):
    """One panel per kind group, one line per model. rows: (model, kind group, layer, mean, lowest seed, highest seed),
    or with a seventh column, the SD over slots, drawn as dotted lines at the mean plus and minus one SD; in layer order."""
    figure, axes = plt.subplots(1, len(kind_groups), figsize=(5.5 * len(kind_groups), 4.5), sharey=True, squeeze=False)
    for panel, kind_group in zip(axes[0], kind_groups):
        for model in [model for model in MODELS if any(row[0] == model for row in rows)]:
            layers, means, lowest, highest, *sd_over_slots = zip(*[row[2:] for row in rows if row[:2] == (model, kind_group)])
            # a model keeps its color from the H1 figure
            color = f"C{MODELS.index(model)}"
            # drawn before the mean so it lies behind it; the y axis scales to fit them, so none is clipped
            for sd in sd_over_slots:
                for side in (1, -1):
                    panel.plot(layers, [mean + side * spread for mean, spread in zip(means, sd)],
                               color=color, linestyle=":", linewidth=0.8)
            panel.plot(layers, means, color=color, marker="o", markersize=3, label=model)
            panel.fill_between(layers, lowest, highest, color=color, alpha=0.2, linewidth=0)
        panel.set_title(kind_group)
        panel.set_xticks(layers, ["embedding", *map(str, layers[1:-1]), "final norm"], rotation=90, fontsize=7)
        panel.set_xlabel("layer")
        panel.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    legend_title = "band: lowest to highest seed" + ("\ndotted: mean ± 1 SD over slots" if len(rows[0]) == 7 else "")
    axes[0][-1].legend(fontsize="small", title=legend_title, title_fontsize="small")
    figure.tight_layout()
    figure.savefig(f"results/pipeline/figures/{file_name}.png", dpi=150)
    plt.close(figure)


H5_ORDER = "mean over a slot's swaps, then seeds, then slots"
by_kind_group = """SELECT model, kind_group, layer, {0}, {0}_lowest_seed, {0}_highest_seed FROM h5_by_kind_group ORDER BY layer"""
word_cosine = database.execute("""
    SELECT model, kind_group, layer, word_cosine, word_cosine_lowest_seed, word_cosine_highest_seed, word_cosine_sd_over_slots
    FROM h5_by_kind_group ORDER BY layer""").fetchall()
draw_layers(word_cosine, ["natural", "rule-based", "random letters"],
            f"word-state cosine, original vs swap\n({H5_ORDER})", "h5_word_cosine_by_kind")
draw_layers(database.execute(by_kind_group.format("word_share_of_random")).fetchall(), ["natural", "rule-based"],
            f"(1 - word-state cosine) / (1 - that of random letters)\n({H5_ORDER})", "h5_share_of_random_letters")
draw_layers(word_cosine,
            ["natural, to a more common spelling", "natural, to an as common spelling", "natural, to a rarer spelling"],
            f"word-state cosine, original vs swap\n({H5_ORDER})", "h5_natural_by_commonness")
draw_layers(database.execute(by_kind_group.format("tweet_cosine")).fetchall(), ["natural", "rule-based", "random letters"],
            f"tweet-state cosine, original vs swap\n({H5_ORDER})", "h5_tweet_cosine_by_kind")

illustrated = database.execute("""
    SELECT tweet_id, position, before FROM h5_slots WHERE kind_group IN ('natural', 'rule-based', 'random letters')
    GROUP BY tweet_id, position, before HAVING count(DISTINCT kind_group) = 3
    ORDER BY tweet_id = '35088' AND before = 'kahan' DESC, tweet_id::INTEGER, position LIMIT 5""").fetchall()
for tweet_id, position, word in illustrated:
    rows = database.execute("""
        SELECT model, kind_group, layer, avg(word_cosine), min(word_cosine), max(word_cosine) FROM h5_slots
        WHERE tweet_id = ? AND position = ? GROUP BY ALL ORDER BY layer""", [tweet_id, position]).fetchall()
    draw_layers(rows, ["natural", "rule-based", "random letters"],
                f'dev tweet {tweet_id}, "{word}": word-state cosine\n(mean over the slot\'s swaps, then seeds)',
                f"h5_slot_{tweet_id}_{word}")

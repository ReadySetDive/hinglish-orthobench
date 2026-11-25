"""The measures and the H1, H2 and H3 tables, in DuckDB SQL, from the swap list and the scoring logs.

score       softmax of the three logits
lead        a label's score minus the larger of the other two scores
LD          lead after minus lead before, of the label the model chose on the original tweet
flip        the label chosen after differs from the one chosen before
wipe-out LD of a slot = mean of (LD with the word removed, mean LD over its random-letter draws)
LDR         sum of LD over a set of swaps / sum of wipe-out LD at those swaps' slots, pooled over seeds; a slot without a
            wipe-out LD (no random-letter draw: see pipeline.swaps) is left out of both sums
macro-F1 lost to one swap: over the 2,784 dev tweets that have a slot, macro-F1 on the original tweets minus macro-F1
            when each tweet gets one random swap of the kind. A tweet's chance of each label is the mean over its slots
            of the mean over a slot's swaps of that kind, and macro-F1 is computed from those expected counts. A tweet with
            no swap of a given kind keeps its original label. Per run, then the mean over seeds. In points (0.01 macro-F1).
H3's macro-F1 is over all 3,000 original dev tweets.
edit distance: Levenshtein distance between the old and new spelling (DuckDB levenshtein)
kind        the kind of change of a swap: natural, a rule-based function (noise_*), word removed, random letters
A run is one model x one training treatment x one seed; the TF-IDF baselines have no seed.

Reads   results/pipeline/dev/swaps.jsonl, results/pipeline/logs/*.jsonl.gz, SentiMix dev (gold labels)
Writes  results/pipeline/pipeline.duckdb    tables swaps, gold, logged, outcomes, h1_loss_by_kind, h2_by_edit_distance, h3_by_training
        results/pipeline/tables.md          the three tables

  uv run python -m pipeline.tables
"""

import duckdb

from data import LABELS, load_sentimix

MODEL_NAMES = {"word-tfidf": "word TF-IDF",
               "character-tfidf": "character TF-IDF",
               "mmbert-base": "mmBERT-base",
               "hingmbert-1b": "HingMBERT 1B",
               "hingmbert-2b": "HingMBERT 2B",
               "hingroberta": "HingRoBERTa"}

database = duckdb.connect("results/pipeline/pipeline.duckdb")
database.execute("CREATE OR REPLACE TABLE swaps AS SELECT * FROM read_json('results/pipeline/dev/swaps.jsonl')")
database.execute("CREATE OR REPLACE TABLE gold (tweet_id VARCHAR, gold INTEGER)")
database.executemany("INSERT INTO gold VALUES (?, ?)",
                     # DuckDB list positions start at 1
                     [(tweet["id"], LABELS.index(tweet["label"]) + 1) for tweet in load_sentimix("dev")])
model_name = "CASE " + " ".join(f"WHEN split_part(run, '__', 1) = '{code}' THEN '{name}'" for code, name in MODEL_NAMES.items()) + " END"
database.execute(rf"""CREATE OR REPLACE TABLE logged AS
    WITH logs AS (
        SELECT regexp_extract(filename, '([^/]+)\.jsonl\.gz$', 1) AS run, tweet_id, swap, logits
        FROM read_json('results/pipeline/logs/*.jsonl.gz', filename = true,
                       columns = {{tweet_id: 'VARCHAR', swap: 'BIGINT', logits: 'DOUBLE[]'}}))
    SELECT run,
           {model_name} AS model,
           split_part(run, '__', 2) AS training,
           TRY_CAST(regexp_extract(run, '__s(\d+)$', 1) AS INTEGER) AS seed,   -- NULL for the TF-IDF runs, which have no seed
           tweet_id,
           swap,
           list_transform(logits, lambda x: exp(x - list_max(logits))
                                            / list_sum(list_transform(logits, lambda y: exp(y - list_max(logits))))) AS score
    FROM logs""")
database.execute("""CREATE OR REPLACE TABLE outcomes AS
    WITH paired AS (
        SELECT a.run, a.model, a.training, a.seed, a.swap, b.score AS score_before, a.score AS score_after,
               list_position(b.score, list_max(b.score)) AS chosen
        FROM logged a JOIN logged b ON b.run = a.run AND b.tweet_id = a.tweet_id AND b.swap IS NULL AND a.swap IS NOT NULL),
    measured AS (
        SELECT *,
               list_position(score_after, list_max(score_after)) AS chosen_after,
               (score_after[chosen] - list_max(list_filter(score_after, lambda x, i: i <> chosen)))
               - (score_before[chosen] - list_max(list_filter(score_before, lambda x, i: i <> chosen))) AS ld
        FROM paired),
    wipeout AS (
        SELECT run, tweet_id, position,
               (avg(ld) FILTER (WHERE kind = 'word removed') + avg(ld) FILTER (WHERE kind = 'random letters')) / 2 AS wipeout_ld
        FROM measured JOIN swaps USING (swap) GROUP BY ALL)
    SELECT m.run, m.model, m.training, m.seed, s.*, levenshtein(s.before, s.after) AS edit_distance,
           m.chosen, m.chosen_after, m.chosen_after <> m.chosen AS flipped, m.ld, w.wipeout_ld
    FROM measured m JOIN swaps s USING (swap) JOIN wipeout w USING (run, tweet_id, position)""")

database.execute("""CREATE OR REPLACE TABLE h1_loss_by_kind AS
    WITH per_slot AS (
        SELECT run, kind, tweet_id, position, label, avg((chosen_after = label)::INT) AS share
        FROM outcomes CROSS JOIN range(1, 4) labels(label) WHERE training = 'none-train' GROUP BY ALL),
    per_tweet AS (
        SELECT run, kind, tweet_id, label, avg(share) AS share FROM per_slot GROUP BY ALL),
    original AS (
        SELECT DISTINCT run, model, seed, tweet_id, label, (chosen = label)::INT AS share
        FROM outcomes CROSS JOIN range(1, 4) labels(label) WHERE training = 'none-train'),
    one_swap AS (
        SELECT o.run, o.model, o.seed, k.kind, o.tweet_id, o.label, coalesce(t.share, o.share) AS share
        FROM original o CROSS JOIN (SELECT DISTINCT kind FROM swaps) k
        LEFT JOIN per_tweet t ON t.run = o.run AND t.kind = k.kind AND t.tweet_id = o.tweet_id AND t.label = o.label
        UNION ALL
        SELECT run, model, seed, 'original', tweet_id, label, share FROM original),
    per_label AS (
        SELECT run, model, seed, kind, label,
               2 * sum(share * (gold = label)::INT) / (sum(share) + sum((gold = label)::INT)) AS f1
        FROM one_swap JOIN gold USING (tweet_id) GROUP BY ALL),
    macro_f1 AS (
        SELECT run, model, seed, kind, avg(f1) AS macro_f1 FROM per_label GROUP BY ALL),
    lost AS (
        SELECT a.model, a.kind, avg(100 * (o.macro_f1 - a.macro_f1)) AS points_lost
        FROM macro_f1 a JOIN macro_f1 o ON o.run = a.run AND o.kind = 'original'
        WHERE a.kind <> 'original' GROUP BY ALL),
    pooled AS (
        SELECT model, kind,
               sum(ld) FILTER (WHERE wipeout_ld IS NOT NULL) / sum(wipeout_ld) AS ldr,
               100 * avg(flipped::INT) AS flip_rate,
               count(*) AS swaps
        FROM outcomes WHERE training = 'none-train' GROUP BY ALL)
    SELECT model, kind, avg(points_lost) OVER (PARTITION BY kind) AS noise_level, points_lost, ldr, flip_rate, swaps
    FROM lost JOIN pooled USING (model, kind)
    ORDER BY noise_level, model""")
database.execute("""CREATE OR REPLACE TABLE h2_by_edit_distance AS
    SELECT model, kind, edit_distance,
           count(*) AS swaps,
           sum(ld) FILTER (WHERE wipeout_ld IS NOT NULL) / sum(wipeout_ld) AS ldr,
           100 * avg(flipped::INT) AS flip_rate
    FROM outcomes WHERE training = 'none-train' AND (kind = 'natural' OR kind LIKE 'noise_%')
    GROUP BY ALL ORDER BY model, edit_distance, kind""")
database.execute("""CREATE OR REPLACE TABLE h3_by_training AS
    WITH chosen AS (
        SELECT run, model, training, tweet_id, list_position(score, list_max(score)) AS chosen FROM logged WHERE swap IS NULL),
    per_label AS (
        SELECT run, model, training, label,
               2 * sum((chosen = label AND gold = label)::INT) / (sum((chosen = label)::INT) + sum((gold = label)::INT)) AS f1
        FROM chosen JOIN gold USING (tweet_id) CROSS JOIN range(1, 4) labels(label) GROUP BY ALL),
    macro_f1 AS (
        SELECT model, training, count(DISTINCT run) AS seeds, avg(f1) AS macro_f1 FROM per_label GROUP BY ALL),
    ldr AS (
        SELECT model, training,
               sum(ld) FILTER (WHERE kind = 'natural' AND wipeout_ld IS NOT NULL)
               / sum(wipeout_ld) FILTER (WHERE kind = 'natural') AS natural_ldr,
               sum(ld) FILTER (WHERE kind LIKE 'noise_%' AND wipeout_ld IS NOT NULL)
               / sum(wipeout_ld) FILTER (WHERE kind LIKE 'noise_%') AS rule_based_ldr
        FROM outcomes GROUP BY ALL)
    SELECT model, training, seeds, macro_f1, natural_ldr, rule_based_ldr
    FROM macro_f1 JOIN ldr USING (model, training) ORDER BY model, training""")

tweets_with_a_slot = database.execute("SELECT count(DISTINCT tweet_id) FROM swaps").fetchone()[0]
LDR_HEADER = "LDR (sum of LD / sum of wipe-out LD, over swaps and seeds)"
HEADERS = {
    "h1_loss_by_kind": (
        f"H1. Per model and kind of change, none-train runs, over the {tweets_with_a_slot:,} dev tweets that have a slot. "
        "Kinds ordered by noise level.",
        ["model",
         "kind of change",
         "noise level (macro-F1 lost in points, mean over models)",
         "macro-F1 lost to one swap (points, mean over seeds)",
         LDR_HEADER,
         "flip rate (% of swaps, seeds pooled)",
         "swaps (count, all seeds)"]),
    "h2_by_edit_distance": (
        "H2. Per model, edit distance and kind of change, none-train runs, natural and rule-based swaps.",
        ["model",
         "kind of change",
         "edit distance",
         "swaps (count, all seeds)",
         LDR_HEADER,
         "flip rate (% of swaps, seeds pooled)"]),
    "h3_by_training": (
        "H3. Per model and training treatment.",
        ["model",
         "training treatment",
         "seeds (count)",
         "macro-F1 on all 3,000 original dev tweets (mean over seeds)",
         f"natural swaps: {LDR_HEADER}",
         f"rule-based swaps: {LDR_HEADER}"]),
}
with open("results/pipeline/tables.md", "w", encoding="utf-8", newline="\n") as tables_file:
    for table, (caption, header) in HEADERS.items():
        rows = database.execute(f"SELECT * FROM {table}").fetchall()
        tables_file.write(f"{caption}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        tables_file.writelines("| " + " | ".join(f"{value:.3f}" if isinstance(value, float) else str(value) for value in row) + " |\n"
                               for row in rows)
        tables_file.write("\n")
        print(f"{table}: {len(rows)} rows")
database.close()

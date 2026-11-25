"""The measures and the H1, H2, H3 and H5 tables, in DuckDB SQL, from the swap list and the scoring logs.

score       softmax of the three logits
lead        a label's score minus the larger of the other two scores
LD          lead after minus lead before, of the label the model chose on the original tweet
flip        the label chosen after differs from the one chosen before
erasure LD of a slot = mean of (LD with the word removed, mean LD over its random-letter draws)
LDR         sum of LD over a set of swaps / sum of erasure LD at those swaps' slots, pooled over seeds; a slot without a
            erasure LD (no random-letter draw: see pipeline.swaps) is left out of both sums
macro-F1 lost to one swap: over the 2,784 dev tweets that have a slot, macro-F1 on the original tweets minus macro-F1
            when each tweet gets one random swap of the kind. A tweet's chance of each label is the mean over its slots
            of the mean over a slot's swaps of that kind, and macro-F1 is computed from those expected counts. A tweet with
            no swap of a given kind keeps its original label. Per run, then the mean over seeds. In points (0.01 macro-F1).
            H2's is the same with the swaps of the kind restricted to one edit distance.
H3's macro-F1 is over all 3,000 original dev tweets.
edit distance: Levenshtein distance between the old and new spelling (DuckDB levenshtein)
kind        the kind of change of a swap: natural, a rule-based function (noise_*), word removed, random letters
A run is one model x one training treatment x one seed; the TF-IDF baselines have no seed.

H5, from the layer cosines of pipeline.layer_cosine, per model, kind group and layer:
kind group  natural, rule-based (the ten functions together) or random letters; natural also split by how common the
            new spelling is in its raft against the old one (the raft's counts): to a more common, an as common or a
            rarer spelling
share of random letters     (1 - cosine) / (1 - the cosine of random letters at the same slot, model, seed and layer);
            a slot without random letters is left out
Averaged in this order: over a slot's swaps of the kind group (h5_slots, per seed), then over seeds, then over slots
(h5_by_kind_group). The lowest and highest seed are each seed's mean over slots. The SD over slots is the sample standard
deviation of the slots' values that the mean over slots averages. Of the word-state cosine also: the 25th percentile,
median and 75th percentile over slots (interpolated linearly between the two nearest slots), the share of slots below
0.3 (the collapsed slots), and the mean and SD over the top 80% of slots (the highest ceil(0.8 x slots) values at that
layer, ties broken by tweet id and position), for the massive activations that from layer 13 collapse the cosine at a
minority of slots.

Incremental: swaps, loaded_logs, logged, outcomes and layer_cosine are kept between runs of this step, and each run loads only the
logs not in the database yet, one log at a time, so memory holds one log whatever the number of runs. Every other table
is rebuilt each time. A log whose row count differs from the one loaded stops the step. To rebuild from nothing (a new
swap list, a log scored again), delete results/pipeline/pipeline.duckdb and its .wal.

Reads   results/pipeline/dev/swaps.jsonl, results/pipeline/logs/*.jsonl.gz, results/pipeline/logs/layer-cosine/*.parquet,
        SentiMix dev (gold labels), data/raw/sm80/rafts.json (the spellings' counts)
Writes  results/pipeline/pipeline.duckdb    tables swaps, gold, loaded_logs (each log loaded and its rows), logged,
                                            outcomes, h1_loss_by_kind, h2_by_edit_distance, h3_by_training,
                                            spelling_counts, layer_cosine, h5_slots, h5_by_kind_group
        results/pipeline/tables.md          the H1, H2 and H3 tables

  uv run python -m pipeline.tables
"""

import glob
import gzip
import json
import os

import duckdb

from data import LABELS, load_sentimix
from data._raw import sm80_rafts_path

# DuckDB's default memory limit is 80% of the machine's RAM, which on a shared machine takes every other process down
# with it. Past the limit, joins and aggregates spill to results/pipeline/pipeline.duckdb.tmp (DuckDB's default).
MEMORY_LIMIT = "8GB"
THREADS = 4
# no step should spill more than this; a query that does has gone wrong and should stop rather than fill the disk
TEMPORARY_DIRECTORY_LIMIT = "20GB"

MODEL_NAMES = {"word-tfidf": "word TF-IDF",
               "character-tfidf": "character TF-IDF",
               "mmbert-base": "mmBERT-base",
               "hingmbert-1b": "HingMBERT 1B",
               "hingmbert-2b": "HingMBERT 2B",
               "hingroberta": "HingRoBERTa"}

database = duckdb.connect("results/pipeline/pipeline.duckdb",
                          config={"memory_limit": MEMORY_LIMIT,
                                  "threads": THREADS,
                                  "max_temp_directory_size": TEMPORARY_DIRECTORY_LIMIT})
# Built once: outcomes and layer_cosine already hold its rows, and the logs' swap numbers refer to it
database.execute("CREATE TABLE IF NOT EXISTS swaps AS SELECT * FROM read_json('results/pipeline/dev/swaps.jsonl')")
database.execute("CREATE OR REPLACE TABLE gold (tweet_id VARCHAR, gold INTEGER)")
database.executemany("INSERT INTO gold VALUES (?, ?)",
                     # DuckDB list positions start at 1
                     [(tweet["id"], LABELS.index(tweet["label"]) + 1) for tweet in load_sentimix("dev")])
model_name = "CASE " + " ".join(f"WHEN split_part(run, '__', 1) = '{code}' THEN '{name}'" for code, name in MODEL_NAMES.items()) + " END"

database.execute("CREATE TABLE IF NOT EXISTS loaded_logs (log_path VARCHAR, log_rows BIGINT)")
loaded_rows = dict(database.execute("SELECT log_path, log_rows FROM loaded_logs").fetchall())
# A database built before loaded_logs has no record of its logs, so every log would be loaded again on top of its rows
if not loaded_rows and database.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'logged'").fetchone()[0]:
    raise ValueError("results/pipeline/pipeline.duckdb was built before loaded_logs. "
                     "Delete it and its .wal to rebuild from nothing.")


def is_new(log_path, log_rows):
    if log_path in loaded_rows and log_rows != loaded_rows[log_path]:
        raise ValueError(f"{log_path} has {log_rows:,} rows, {loaded_rows[log_path]:,} when it was loaded: it was replaced. "
                         "Delete results/pipeline/pipeline.duckdb and its .wal to rebuild from nothing.")
    return log_path not in loaded_rows


rows_per_log = database.execute("SELECT (SELECT count(*) FROM gold) + (SELECT count(*) FROM swaps)").fetchone()[0]
for log_path in sorted(glob.glob("results/pipeline/logs/*.jsonl.gz")):
    with gzip.open(log_path) as log:
        log_rows = sum(1 for line in log)
    if not is_new(log_path, log_rows):
        continue
    if log_rows != rows_per_log:
        raise ValueError(f"{log_path} has {log_rows:,} rows, not one per original dev tweet and swap ({rows_per_log:,})")
    run = os.path.basename(log_path).removesuffix(".jsonl.gz")
    # One transaction per log, so a run killed midway leaves nothing of that log behind
    database.execute("BEGIN TRANSACTION")
    database.execute(rf"""CREATE TEMP TABLE run_logged AS
        WITH log AS (
            SELECT '{run}' AS run, tweet_id, swap, logits
            FROM read_json('{log_path}', columns = {{tweet_id: 'VARCHAR', swap: 'BIGINT', logits: 'DOUBLE[]'}}))
        SELECT run,
               {model_name} AS model,
               split_part(run, '__', 2) AS training,
               TRY_CAST(regexp_extract(run, '__s(\d+)$', 1) AS INTEGER) AS seed,   -- NULL for the TF-IDF runs, which have no seed
               tweet_id,
               swap,
               list_transform(logits, lambda x: exp(x - list_max(logits))
                                                / list_sum(list_transform(logits, lambda y: exp(y - list_max(logits))))) AS score
        FROM log""")
    database.execute("""CREATE TEMP TABLE run_outcomes AS
        WITH paired AS (
            SELECT a.run, a.model, a.training, a.seed, a.swap, b.score AS score_before, a.score AS score_after,
                   list_position(b.score, list_max(b.score)) AS chosen
            FROM run_logged a JOIN run_logged b ON b.tweet_id = a.tweet_id AND b.swap IS NULL AND a.swap IS NOT NULL),
        measured AS (
            SELECT *,
                   list_position(score_after, list_max(score_after)) AS chosen_after,
                   (score_after[chosen] - list_max(list_filter(score_after, lambda x, i: i <> chosen)))
                   - (score_before[chosen] - list_max(list_filter(score_before, lambda x, i: i <> chosen))) AS ld
            FROM paired),
        wipeout AS (
            SELECT tweet_id, position,
                   (avg(ld) FILTER (WHERE kind = 'word removed') + avg(ld) FILTER (WHERE kind = 'random letters')) / 2 AS wipeout_ld
            FROM measured JOIN swaps USING (swap) GROUP BY ALL)
        SELECT m.run, m.model, m.training, m.seed, s.*, levenshtein(s.before, s.after) AS edit_distance,
               m.chosen, m.chosen_after, m.chosen_after <> m.chosen AS flipped, m.ld, w.wipeout_ld
        FROM measured m JOIN swaps s USING (swap) JOIN wipeout w USING (tweet_id, position)""")
    database.execute("CREATE TABLE IF NOT EXISTS logged AS FROM run_logged WITH NO DATA")
    database.execute("INSERT INTO logged FROM run_logged")
    database.execute("CREATE TABLE IF NOT EXISTS outcomes AS FROM run_outcomes WITH NO DATA")
    database.execute("INSERT INTO outcomes FROM run_outcomes")
    database.execute("INSERT INTO loaded_logs VALUES (?, ?)", [log_path, log_rows])
    database.execute("DROP TABLE run_logged")
    database.execute("DROP TABLE run_outcomes")
    database.execute("COMMIT")
    print(f"{run}: loaded")

# Macro-F1 lost to one swap from a set of swaps: for H1 a kind (edit distance NULL), for H2 a kind at one edit distance.
# Both come from this one computation, so they cannot drift apart. A rule-based function makes all its swaps at one edit
# distance, so its H2 set is its H1 set and its macro-F1 lost in h2_by_edit_distance equals the one in h1_loss_by_kind.
# One run at a time: over all runs at once, per_slot alone has a row per run, slot, set of swaps and label
database.execute("""CREATE OR REPLACE TEMP TABLE one_swap_macro_f1
    (run VARCHAR, model VARCHAR, seed INTEGER, kind VARCHAR, edit_distance BIGINT, macro_f1 DOUBLE)""")
for (run,) in database.execute("SELECT DISTINCT run FROM outcomes WHERE training = 'none-train'").fetchall():
    database.execute(f"""INSERT INTO one_swap_macro_f1
        WITH outcomes_of_run AS (
            SELECT * FROM outcomes WHERE run = '{run}'),
        swap_sets AS (
            SELECT run, kind, NULL AS edit_distance, tweet_id, position, chosen_after FROM outcomes_of_run
            UNION ALL
            SELECT run, kind, edit_distance, tweet_id, position, chosen_after FROM outcomes_of_run
            WHERE kind = 'natural' OR kind LIKE 'noise_%'),
        per_slot AS (
            SELECT run, kind, edit_distance, tweet_id, position, label, avg((chosen_after = label)::INT) AS share
            FROM swap_sets CROSS JOIN range(1, 4) labels(label) GROUP BY ALL),
        per_tweet AS (
            SELECT run, kind, edit_distance, tweet_id, label, avg(share) AS share FROM per_slot GROUP BY ALL),
        original AS (
            SELECT DISTINCT run, model, seed, tweet_id, label, (chosen = label)::INT AS share
            FROM outcomes_of_run CROSS JOIN range(1, 4) labels(label)),
        one_swap AS (
            SELECT o.run, o.model, o.seed, s.kind, s.edit_distance, o.tweet_id, o.label, coalesce(t.share, o.share) AS share
            FROM original o CROSS JOIN (SELECT DISTINCT kind, edit_distance FROM per_tweet) s
            LEFT JOIN per_tweet t ON t.run = o.run AND t.kind = s.kind AND t.edit_distance IS NOT DISTINCT FROM s.edit_distance
                                     AND t.tweet_id = o.tweet_id AND t.label = o.label
            UNION ALL
            SELECT run, model, seed, 'original', NULL, tweet_id, label, share FROM original),
        per_label AS (
            SELECT run, model, seed, kind, edit_distance, label,
                   2 * sum(share * (gold = label)::INT) / (sum(share) + sum((gold = label)::INT)) AS f1
            FROM one_swap JOIN gold USING (tweet_id) GROUP BY ALL)
        SELECT run, model, seed, kind, edit_distance, avg(f1) AS macro_f1 FROM per_label GROUP BY ALL""")
database.execute("""CREATE OR REPLACE TEMP TABLE points_lost AS
    SELECT a.model, a.kind, a.edit_distance, avg(100 * (o.macro_f1 - a.macro_f1)) AS points_lost
    FROM one_swap_macro_f1 a JOIN one_swap_macro_f1 o ON o.run = a.run AND o.kind = 'original'
    WHERE a.kind <> 'original' GROUP BY ALL""")
database.execute("""CREATE OR REPLACE TABLE h1_loss_by_kind AS
    WITH lost AS (
        SELECT model, kind, points_lost FROM points_lost WHERE edit_distance IS NULL),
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
    WITH pooled AS (
        SELECT model, kind, edit_distance,
               count(*) AS swaps,
               sum(ld) FILTER (WHERE wipeout_ld IS NOT NULL) / sum(wipeout_ld) AS ldr,
               100 * avg(flipped::INT) AS flip_rate
        FROM outcomes WHERE training = 'none-train' AND (kind = 'natural' OR kind LIKE 'noise_%')
        GROUP BY ALL)
    SELECT pooled.*, points_lost
    FROM pooled JOIN points_lost USING (model, kind, edit_distance)
    ORDER BY model, edit_distance, kind""")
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

database.execute("CREATE OR REPLACE TABLE spelling_counts (spelling VARCHAR, count INTEGER)")
database.executemany("INSERT INTO spelling_counts VALUES (?, ?)",
                     [spelling_count for raft in json.load(open(sm80_rafts_path(), encoding="utf-8"))
                      for spelling_count in raft["spellings"].items()])
for log_path in sorted(glob.glob("results/pipeline/logs/layer-cosine/*.parquet")):
    log_rows = database.execute(f"SELECT count(*) FROM read_parquet('{log_path}')").fetchone()[0]
    if not is_new(log_path, log_rows):
        continue
    run = os.path.basename(log_path).removesuffix(".parquet")
    database.execute("BEGIN TRANSACTION")
    database.execute(rf"""CREATE TEMP TABLE run_layer_cosine AS
        WITH log AS (
            SELECT '{run}' AS run, swap, layer, word_cosine, tweet_cosine FROM read_parquet('{log_path}'))
        SELECT {model_name} AS model, CAST(regexp_extract(run, '__s(\d+)$', 1) AS INTEGER) AS seed,
               s.*, layer, word_cosine, tweet_cosine
        FROM log JOIN swaps s USING (swap)""")
    database.execute("CREATE TABLE IF NOT EXISTS layer_cosine AS FROM run_layer_cosine WITH NO DATA")
    database.execute("INSERT INTO layer_cosine FROM run_layer_cosine")
    database.execute("INSERT INTO loaded_logs VALUES (?, ?)", [log_path, log_rows])
    database.execute("DROP TABLE run_layer_cosine")
    database.execute("COMMIT")
    print(f"{run} layer cosines: loaded")
database.execute("""CREATE OR REPLACE TABLE h5_slots AS
    WITH grouped AS (
        SELECT *, CASE WHEN kind LIKE 'noise_%' THEN 'rule-based' ELSE kind END AS kind_group FROM layer_cosine
        UNION ALL
        SELECT c.*,
               CASE WHEN new.count > old.count THEN 'natural, to a more common spelling'
                    WHEN new.count < old.count THEN 'natural, to a rarer spelling'
                    ELSE 'natural, to an as common spelling' END
        FROM layer_cosine c JOIN spelling_counts old ON old.spelling = c.before JOIN spelling_counts new ON new.spelling = c.after
        WHERE kind = 'natural'),
    per_slot AS (
        SELECT model, seed, tweet_id, position, before, kind_group, layer,
               count(*) AS swaps, avg(word_cosine) AS word_cosine, avg(tweet_cosine) AS tweet_cosine
        FROM grouped GROUP BY ALL)
    SELECT p.*, (1 - p.word_cosine) / (1 - r.word_cosine) AS word_share_of_random
    FROM per_slot p LEFT JOIN (SELECT * FROM per_slot WHERE kind_group = 'random letters') r
        USING (model, seed, tweet_id, position, layer)""")
# Separates the collapsed slots, whose word-state cosine falls to about -0.1, from ordinary low cosines; chosen after
# looking at the data
COLLAPSED_WORD_COSINE = 0.3
database.execute(f"""CREATE OR REPLACE TABLE h5_by_kind_group AS
    WITH over_seeds AS (
        SELECT model, tweet_id, position, kind_group, layer,
               avg(word_cosine) AS word_cosine, avg(tweet_cosine) AS tweet_cosine, avg(word_share_of_random) AS word_share_of_random
        FROM h5_slots GROUP BY ALL),
    -- Ranked per layer, so the slots in the top 80% differ from layer to layer. Ties are broken by tweet id and position,
    -- so exactly ceil(0.8 x slots) are kept.
    ranked AS (
        SELECT *,
               row_number() OVER (PARTITION BY model, kind_group, layer ORDER BY word_cosine DESC, tweet_id, position)
               <= ceil(0.8 * count(*) OVER (PARTITION BY model, kind_group, layer)) AS in_word_cosine_top80
        FROM over_seeds),
    over_slots AS (
        SELECT model, kind_group, layer, count(*) AS slots,
               avg(word_cosine) AS word_cosine,
               stddev_samp(word_cosine) AS word_cosine_sd_over_slots,
               quantile_cont(word_cosine, 0.25) AS word_cosine_p25,
               median(word_cosine) AS word_cosine_median,
               quantile_cont(word_cosine, 0.75) AS word_cosine_p75,
               avg((word_cosine < {COLLAPSED_WORD_COSINE})::INT) AS word_cosine_share_below_0_3,
               count(*) FILTER (WHERE in_word_cosine_top80) AS slots_top80,
               avg(word_cosine) FILTER (WHERE in_word_cosine_top80) AS word_cosine_top80,
               stddev_samp(word_cosine) FILTER (WHERE in_word_cosine_top80) AS word_cosine_top80_sd,
               avg(tweet_cosine) AS tweet_cosine,
               stddev_samp(tweet_cosine) AS tweet_cosine_sd_over_slots,
               avg(word_share_of_random) AS word_share_of_random
        FROM ranked GROUP BY ALL),
    per_seed AS (
        SELECT model, seed, kind_group, layer,
               avg(word_cosine) AS word_cosine, avg(tweet_cosine) AS tweet_cosine, avg(word_share_of_random) AS word_share_of_random
        FROM h5_slots GROUP BY ALL)
    SELECT o.*,
           min(s.word_cosine) AS word_cosine_lowest_seed, max(s.word_cosine) AS word_cosine_highest_seed,
           min(s.tweet_cosine) AS tweet_cosine_lowest_seed, max(s.tweet_cosine) AS tweet_cosine_highest_seed,
           min(s.word_share_of_random) AS word_share_of_random_lowest_seed,
           max(s.word_share_of_random) AS word_share_of_random_highest_seed
    FROM over_slots o JOIN per_seed s USING (model, kind_group, layer) GROUP BY ALL ORDER BY model, kind_group, layer""")

tweets_with_a_slot = database.execute("SELECT count(DISTINCT tweet_id) FROM swaps").fetchone()[0]
LDR_HEADER = "LDR (sum of LD / sum of erasure LD, over swaps and seeds)"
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
         "flip rate (% of swaps, seeds pooled)",
         "macro-F1 lost to one swap of the kind at the edit distance (points, mean over seeds)"]),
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

# Methods

How one respelled Hindi word in a Hinglish tweet moves sentiment classifiers on SentiMix. This file covers the data
sources, the five hypotheses, and every step in between. It describes the method only and states no result.
Paths are relative to the repo root (branch `main`). The code is the authority:
`pipeline/` (`python -m pipeline` prints the run order), `variants/spelling_noise.py`, `data/`, `models/`.

## 1. Question and hypotheses

**Question.** When one Hindi word of a SentiMix tweet is given a different spelling, by how much does each model's
prediction move, and does Hinglish pretraining or training on denormalized tweets change that?

| | Hypothesis, verbatim | What is compared |
|---|---|---|
| H1 | "Models given pretraining on Hinglish lose less score due to increased levels of spelling noise than word models and mmBERT-base." | Macro-F1 lost to one swap and LDR, per kind of change: the Hinglish-pretrained encoders (HingMBERT 1B, HingMBERT 2B (ours), HingRoBERTa) against mmBERT-base and the two TF-IDF baselines ("word models"). |
| H2 | "Rule-based variants produce excessive reduction in score at a given edit distance compared to natural variation." | LDR, flip rate and macro-F1 lost of rule-based swaps (each of the ten functions) against natural swaps at the same edit distance. |
| H3 | "Fine-tuning for the task using realistic natural noise yields better results than fine-tuning using rule-based noise, which might not reflect the actual lexicon." | Dev-set macro-F1 and LDR of encoders fine-tuned on the natural denormalized train set against the rule-based one (and the original train set). |
| H4 | "There is a natural limit to the achievable score on our chosen benchmark due to label noise, one which it would be preferable to evaluate our scores against." | Labels from five Hindi-speaking panelists on test-set tweets, blind to gold, and models against the panel majority. |
| H5 | "Models with extensive Hinglish pretraining show greater prediction stability under spelling noise because they learn a form of rule-based spelling denoising on their own, mapping different spelling variants, including up to a severe noising, into substantially similar internal representations using context." | Layer-by-layer cosine between the swapped word's hidden state in the original tweet and in the swap, in mmBERT-base, HingMBERT 1B and HingMBERT 2B (ours). |

The hypothesis texts are the cards of the plan page, `docs/plan.html`.

## 2. Data sources

### SentiMix

The SemEval-2020 Task 9 Hindi-English dataset of tweets, 3-way sentiment: negative, neutral, positive (this order is
the label order everywhere, `data/schema.py`). Each tweet comes as tokens, pre-tokenized by the task organizers, each
with a language tag: `Hin`, `Eng`, `O` or `EMT`.

| Split | Tweets (count) | Used for |
|---|---|---|
| train | 14,000 | fine-tuning, TF-IDF fitting, denormalized train sets, random-letter frequencies |
| dev set | 3,000 | every swap measure (H1, H2, H3, H5), TF-IDF C selection |
| test set | 3,000 | H4 only; the pipeline never reads it |

`data/_raw.py` downloads the original CoNLL files from the Hugging Face re-upload `RTT1/SentiMix`; test labels come from
`test_labels_hinglish.txt`, and test tokens are repaired from mojibake. `data/loaders.py` then fixes formatting only
(Unicode NFC, control characters to spaces, repeated whitespace collapsed); tokens and tags stay as published.

### The SM80 rafts

A raft is one Hindi word (Devanagari) with the spellings (Roman letters) of it in SentiMix that pass the SM80 rule, with each spelling's
count of uses. The 3,155 SM80 rafts are an input file, `data/raw/sm80/rafts.json`, not built by the pipeline; it
downloads on first use from the public Hugging Face dataset `hinglish-orthobench/sm80-rafts` (how they were built is also shown in `docs/plan.html` and `docs/raft-story.html`). Example: कहाँ = kahan 75, kahn 4, knha 4, kaanha 1, kahaa 1, kahaaa 1, kahaan 1.

**How they were built.** An LLM annotation pass read each word of every tweet of SentiMix in context (all 20,000:
train, dev set and test set), one request per tweet, and wrote for each word with at least one letter the word it stands
for in its standard spelling, with a Devanagari form for every Hindi word. SentiMix's own language tags were not shown.
Answers failing automatic checks were asked again, up to three times. A correction pass then changed 6,600 words in
4,086 tweets. No human check or agreement measure of either pass is
recorded. Each time a Latin-script word was read as one word with an all-Devanagari Hindi form, that is one use
linking the spelling (lowercased) to that Devanagari word, as inflected in the tweet. The exact rule (the query that built `rafts.json`, run outside this repo):

```sql
SELECT [devanagari] AS devanagari, json_group_object(spelled, total_count) AS spellings
FROM hindi_spellings
WHERE fraction_of_spelled >= 0.8 AND regexp_full_match(spelled, '[a-z]+')
GROUP BY devanagari
HAVING count(*) >= 2
```

So a spelling joins the raft of a Devanagari word when at least 80% of its uses that were read as Hindi are that word
(uses read as English, a proper noun, not a word, or another language are not in the denominator), it is letters a to
z only, and the word ends up with at least two such spellings. Counts are summed over all three splits. There is no
minimum number of uses. A spelling can be in at most one raft (`pipeline/slots.py` asserts it on load).

| Funnel stage | Count |
|---|---|
| tweets read | 20,000 |
| words listed (tokens with a letter) | 417,111 |
| uses linked to a Devanagari Hindi word | 186,606 |
| distinct (spelling, Devanagari word) pairs | 19,851 |
| distinct spellings / distinct Devanagari words | 18,625 / 8,365 |
| spellings with letters a to z only | 17,312 |
| pairs passing the 80% rule | 17,996 |
| pairs passing the 80% rule and the letters rule | 16,696 |
| Devanagari words with at least one passing spelling | 7,649 |
| of those, with exactly one (dropped) | 4,494 |
| **rafts** | **3,155** |
| **spellings in rafts** | **12,202** |

Raft size: smallest 2 spellings, median 3, largest 48.

### L3Cube-HingCorpus and the pretrained checkpoints

| Checkpoint | Source |
|---|---|
| mmBERT-base | `jhu-clsp/mmBERT-base`, the multilingual base model, no Hinglish pretraining |
| HingMBERT 1B | mmBERT-base with continued masked-language-model pretraining on about 1B tokens of L3Cube-HingCorpus; `hinglish-orthobench/hing-mmbert-1b` on the Hugging Face Hub |
| HingMBERT 2B (ours) | mmBERT-base with continued masked-language-model pretraining on about 2B tokens of L3Cube-HingCorpus; `hinglish-orthobench/hing-mmbert` on the Hugging Face Hub |
| HingRoBERTa | L3Cube's `l3cube-pune/hing-roberta` |

HingMBERT 1B and HingMBERT 2B (ours) are two separate continued-pretraining runs from mmBERT-base on the same shuffled
L3Cube-HingCorpus stream in the same order; HingMBERT 1B is not a checkpoint of the 2B run, and the 2B run did not
start from it. Beyond tokens seen (1.0B, about 0.7 passes over the corpus, against 2.0B, about 1.4 passes), the runs
differ in peak learning rate (5e-5 against 3e-4), schedule (6% warmup then linear decay to zero, against a 20M-token
warmup, a constant rate, then a 1-sqrt decay over the last 200M tokens), and attention (packed tweets attend to each
other, against per-tweet attention); masking (15%), batch (64 x 512 tokens), optimizer, bf16 precision and seed 544
are shared.

### The label-noise panel (H4)

Five Hindi-speaking panelists relabelled 402 test-set tweets, blind to gold. Shail Shah ran the panel analysis; his panel report gives the results. The panel files are kept separately.

## 3. Units

| Unit | Definition |
|---|---|
| tweet | one SentiMix tweet: id, gold label, tokens, per-token language tags |
| Hindi word / spelling | a Hindi word is a Devanagari form (a raft's key); a spelling is one way of writing it in Roman letters a to z, lowercased |
| raft | one Hindi word with its spellings and their counts (section 2) |
| slot | a token position eligible for a swap (rule below) |
| swap | one slot's spelling replaced by another, the punctuation around it kept and the rest of the tweet unchanged |
| kind of change | what a swap does: 13 kinds (table below) |
| erasure | the two kinds that destroy the word, word removed and random letters, used as the yardstick for LDR |

**Slot** (`pipeline/slots.py`, `slots()`): a token that SentiMix tags `Hin` and whose word, lowercased and stripped of the
punctuation around it, is a spelling in a raft; and not part of a mention, hashtag or contraction: not right after a
token `@`, `#`, `_`, `'` or `’`, not right after a token ending in `@` or `#`, and not right before an apostrophe
followed by `t`, `s`, `re`, `ve`, `ll`, `d` or `m`. The test uses SentiMix's tag and the spelling only, not how that use
was read when the rafts were built. Dev set: 25,315 slots in 2,784 of 3,000 tweets. Train: 115,195 slots in 12,854 of
14,000 tweets.

**Text a model reads.** Every encoder reads `text()` (the TF-IDF baselines read the tokens joined by spaces, below): the tokens rejoined as written (URLs, mentions, hashtags and
contractions put back together, no space before closing punctuation). A respelled word keeps its capitalization (all
capitals for an all-capitals word of two or more letters, a capital first letter, otherwise lowercase) and the punctuation around it.

**Kinds of change** (`pipeline/swaps.py`; dev-set counts of `results/pipeline/dev/swaps.jsonl`). Natural: one swap per other spelling
in the word's raft. Rule-based: each function is called 100 times on the word; the first 10 distinct outputs that
differ from the word are kept (fewer where the function has fewer). Each function returns the word unchanged unless it
is letters a to z only. `random` is seeded once with 544.

| Kind | What it does to the word | Dev swaps (count) |
|---|---|---|
| natural | another spelling of the same raft | 250,495 |
| `noise_insertion` | inserts one random letter a to z at a random position, ends included | 253,150 |
| `noise_deletion` | deletes one random letter (words of two or more letters) | 90,127 |
| `noise_substitution` | replaces one random letter with a different letter | 253,150 |
| `noise_transposition` | swaps one pair of adjacent, different letters | 65,220 |
| `noise_internal_swap` | as transposition, never moving the first or last letter (words of four or more letters) | 23,082 |
| `noise_character_repetition` | doubles one random letter | 90,489 |
| `noise_vowel_deletion` | deletes one vowel (a, e, i, o, u), in words of three or more letters with at least two vowels | 28,413 |
| `noise_final_vowel_extension` | doubles a final vowel | 16,633 |
| `noise_consonant_reduction` | reduces one doubled consonant to one letter | 549 |
| `noise_keyboard` | replaces one letter with a neighbouring QWERTY key | 243,539 |
| word removed | the word taken out, the punctuation around it kept; one per slot | 25,315 |
| random letters | 16 draws of the word's length, letters weighted by their frequency in train's `Hin`-tagged tokens; never the word, a same-length spelling of the slot's other swaps, or an earlier draw (8 to 15 draws at the 363 slots whose word is one letter) | 403,513 |

Totals: 1,743,675 dev swaps; 1,064,352 rule-based; 428,828 erasures. Medini Patil wrote the ten functions
(`variants/spelling_noise.py`).

## 4. Models and runs

| Model | Kind | Fine-tuning learning rate |
|---|---|---|
| word TF-IDF | logistic regression on word TF-IDF | none (C chosen on the dev set) |
| character TF-IDF | logistic regression on character TF-IDF | none (C chosen on the dev set) |
| mmBERT-base | encoder | 5e-5 |
| HingMBERT 1B | encoder | 5e-5 |
| HingMBERT 2B (ours) | encoder | 5e-5 |
| HingRoBERTa | encoder | 2e-5 |

**Encoder fine-tuning** (`pipeline/finetune.py`): a fresh 3-label classification head, full fine-tuning, 3 epochs,
batch 32, linear schedule with warmup over the first 10% of steps, weight decay 0.01, float32 weights with bf16 in
the forward pass, tweets cut at 128 pieces. No checkpoint selection: the model after the last epoch is kept. The dev
set and test set are never read. The seed (1 to 5) is set before the model is built, so it draws the head's initial
weights, and is the Trainer's seed.

**TF-IDF baselines** (`pipeline/tfidf.py`, `models/tfidf.py`): fitted on the original train set as each tweet's tokens joined
by single spaces (as `models/tfidf.py`'s `main()` and the earlier runs fed them, not the encoders' `text()`), and scored on
the same text of every original dev tweet and every swap: the tweet's tokens with the swapped token respelled, or, for word
removed, with the token replaced by its punctuation or left out if it has none. Word TF-IDF: lowercase, tokens split on whitespace, unigrams and bigrams. Character TF-IDF: `char_wb` 2- to
5-grams, lowercase. Both: `min_df` 2, sublinear TF, logistic regression (lbfgs, 2,000 iterations, random state 544), C
chosen from 0.5, 1 and 2 by dev-set macro-F1, then refitted. One model each, no seed.

**Training treatments** (`pipeline/denorm_train.py`). In a denormalized train set every slot of every train tweet is
respelled at once, so the two sets change the same slots and differ only in what each word becomes. Tweets without a
slot keep their text. `random` is seeded with the run's seed, so each seed 1 to 5 has its own pair of sets. All
115,195 slots change in both sets (31.5% of train tokens).

| Training treatment | Code name | Each slot's word becomes |
|---|---|---|
| original | `none-train` | unchanged |
| natural | `denorm-att-train` | a uniform random draw from the other spellings of its raft |
| rule-based | `denorm-rule-train` | `denormalization_rule_based_union`: the ten functions in random order, the output of the first that changes the word |

**Run grid.** A run is one model x one training treatment x one seed.

| Runs | Models | Training treatments | Seeds | Count |
|---|---|---|---|---|
| original training | 4 encoders | `none-train` | 1 to 5 | 20 |
| original training | 2 TF-IDF | `none-train` | none | 2 |
| denormalized training (H3) | 4 encoders | `denorm-att-train`, `denorm-rule-train` | 1 to 5 | 40 |
| H5 layer cosines | mmBERT-base, HingMBERT 1B, HingMBERT 2B (ours) | `none-train` (the fine-tuned models above) | 1 to 3 | 9 |

Each of the 62 runs gets a scoring log (section 5); the nine H5 runs reuse fine-tuned models from the first row.

## 5. Scoring

Every one of the 62 runs is run on every original dev tweet (3,000) and every dev swap (1,743,675) (`pipeline/score.py`
for encoders, batch 512, identical texts run once; `pipeline/tfidf.py` for the baselines). Each run writes one log,
`results/pipeline/logs/MODEL__TRAINING__sSEED.jsonl.gz` (TF-IDF: `MODEL__none-train.jsonl.gz`), with one row per
original tweet and per swap, 1,746,675 rows: `{tweet_id, swap, logits}`, `swap` null for the original tweet, logits in
the order negative, neutral, positive. Logs hold raw logits only (TF-IDF: log-probabilities, whose softmax is the
model's probabilities). Every measure is computed afterwards, in step 7.

H5 (`pipeline/layer_cosine.py`) logs, per run, one row per swap and layer: `{swap, layer, word_cosine, tweet_cosine}`
in `results/pipeline/logs/layer-cosine/MODEL__none-train__sSEED.parquet`.

## 6. Measures, in the order they are computed

All in `pipeline/tables.py` (DuckDB SQL), except the cosines (`pipeline/layer_cosine.py`). Per run unless stated.

| Measure | Definition | Aggregation |
|---|---|---|
| label score | s = softmax of a model's 3 logits, one per label; not calibrated | per tweet or swap |
| lead | of a label: its label score minus the larger of the other two label scores | per tweet or swap |
| chosen label | the label with the highest label score (the first on a tie) | per tweet or swap |
| LD (lead delta) | of a swap: lead after minus lead before, of the label chosen on the original tweet. Negative = the answer lost ground | per swap |
| erasure LD | of a slot: the mean of (LD with the word removed, mean LD over the slot's random-letter draws); null when the slot has no random-letter draw. Code: `wipeout_ld` | per slot |
| LDR | Σ LD over a set of swaps ÷ Σ erasure LD of each swap's slot, one term per swap; swaps whose slot has no erasure LD are left out of both sums. 0 = no effect, 1 = as much as erasing the word | pooled over swaps and seeds |
| flip | the label chosen after the swap differs from the label chosen on the original tweet | per swap |
| flip rate | 100 x flips ÷ swaps | percent of swaps, seeds pooled |
| macro-F1 | the mean over the 3 labels of each label's F1 = 2·TP ÷ (predicted + gold) against SentiMix gold. One point = 0.01 macro-F1 | per run; H3 reports the mean over seeds, on all 3,000 original dev tweets |
| macro-F1 lost to one swap | over the 2,784 dev tweets with a slot: macro-F1 on the original tweets minus macro-F1 when each tweet gets one random swap of the kind. From expected counts: a tweet's chance of each label is the mean over its slots that have swaps of the kind of the mean over a slot's swaps of that kind (share of swaps choosing that label); a tweet with no swap of the kind keeps its original label; label F1 = 2·Σ(chance x gold match) ÷ (Σ chance + gold count). H2: the same with the swaps of the kind restricted to one edit distance (a function's equals its H1 value, each function making swaps at one edit distance) | per run, then mean over seeds; in points |
| noise level | of a kind of change: its macro-F1 lost, mean over the 6 models | per kind; orders the kinds for H1 |
| edit distance | Levenshtein distance between the old and the new spelling (DuckDB `levenshtein`); a transposition counts 2 | per swap |
| word state | at one layer: the mean hidden state over the swapped word's pieces, the punctuation around it left out; each spelling has its own pieces | per text and layer |
| tweet state | at one layer: the mean hidden state over all tokens of the text | per text and layer |
| cosine (H5) | cosine similarity of the word state (and of the tweet state) in the original tweet and in the swap, at each layer: 0 the embedding, 1 to 22 the transformer layers, 23 the final normalization | per swap and layer; averaged over a slot's swaps of the kind group (per seed), then over seeds 1 to 3, then over slots; also the sample SD over slots of those per-slot values (word and tweet state), and of the word-state cosine the 25th percentile, median and 75th percentile over slots (linear interpolation), the share of slots below 0.3 (strictly; the collapsed slots), and the mean and SD over the top 80% of slots at each layer (the highest ceil(0.8 x slots), ties broken by tweet id and position; the kept slots differ by layer) |
| share of random letters (H5) | (1 − a slot's mean word-state cosine for the kind group) ÷ (1 − its mean for random letters), same slot, model, seed and layer; slots without random letters left out | averaged as the cosine |

**H5 sample.** 1,000 dev slots drawn with seed 544, always including the running example (dev tweet 35088, `kahan`);
every swap at those slots except word removed. A slot's original tweet and its swaps go through the model together.
Kind groups: natural, rule-based (the ten functions together), random letters; natural is also split by the new
spelling's raft count against the old one's: to a more common, an as common, or a rarer spelling. The band in the H5
figures runs from the lowest to the highest seed, each seed's mean over slots (in the one-slot figures, each seed's
value at that slot). In the two word-state cosine figures by kind group, dotted lines mark the mean ± 1 SD over slots.

## 7. Per hypothesis

Database: `results/pipeline/pipeline.duckdb`. Text tables: `results/pipeline/tables.md`. Figures:
`results/pipeline/figures/`. The tables as built are also in the team's private Hugging Face dataset `hinglish-orthobench/sentimix-swaps` (section 8).

| | Data | Models and runs | Measures | Where | Read against |
|---|---|---|---|---|---|
| H1 | all dev swaps, 13 kinds; 2,784 dev tweets with a slot | 6 models, `none-train`: 22 runs | macro-F1 lost (mean over seeds), LDR and flip rate (seeds pooled), noise level, per model x kind | table `h1_loss_by_kind`; `tables.md` section "H1."; `h1_loss_by_kind.png` (x: kinds by noise level, y: macro-F1 lost, one line per model) | H1 holds if HingMBERT 1B, HingMBERT 2B (ours) and HingRoBERTa lose less than mmBERT-base and the TF-IDF baselines (plan page) |
| H2 | dev swaps of kind natural and the ten functions | 6 models, `none-train`: 22 runs | LDR and flip rate (seeds pooled), macro-F1 lost (mean over seeds), per model x kind x edit distance | table `h2_by_edit_distance`; `tables.md` section "H2."; `h2_ldr_by_edit_distance.png` (one panel per model, LDR by edit distance, natural against each function, at the edit distances rule-based swaps have: 1 and 2) | each function against natural within the same edit distance, as the hypothesis states it; the plan page states no further criterion |
| H3 | all 3,000 original dev tweets (macro-F1); natural and rule-based dev swaps (LDR) | 4 encoders x 3 training treatments x 5 seeds: 60 runs; the 2 TF-IDF runs appear as `none-train` rows | macro-F1 (mean over seeds), natural LDR and rule-based LDR (pooled over swaps and seeds), per model x training treatment | table `h3_by_training`; `tables.md` section "H3." | `denorm-att-train` against `denorm-rule-train` per model, as the hypothesis states it; the plan page marks H3's result "Mixed" and states under the hypothesis row what that word means |
| H4 | 402 test-set tweets relabelled by five panelists, blind to gold | HingRoBERTa, original training | majority label; unanimous (all five agree), tied (no single most-given label, left out of the model comparison) and disputed (the rest) tweets; Fleiss' κ; macro-F1 against the panel majority | the panel report (not in the pipeline) | the sources state none beyond the hypothesis |
| H5 | 1,000 sampled dev slots, every swap but word removed | mmBERT-base, HingMBERT 1B, HingMBERT 2B (ours), `none-train`, seeds 1 to 3: 9 runs | word-state and tweet-state cosine (mean and SD over slots; for the word state also 25th percentile, median and 75th percentile over slots, share of slots below 0.3, and mean and SD over the top 80% of slots) and share of random letters, per model x kind group x layer | tables `h5_slots` (per seed and slot) and `h5_by_kind_group`; figures `h5_word_cosine_by_kind.png`, `h5_share_of_random_letters.png`, `h5_natural_by_commonness.png`, `h5_tweet_cosine_by_kind.png`, and `h5_slot_TWEETID_WORD.png` for the running example and the four other slots with the lowest tweet ids that have all three kind groups | the Hinglish-pretrained models against mmBERT-base, layer by layer, as the hypothesis states it; the three models are the ones that differ only in Hinglish pretraining (`pipeline/layer_cosine.py`) |

## 8. Reproducing it

All commands from the repo root; everything generated goes to `results/pipeline/` (git-ignored). MODEL:
`mmbert-base`, `hingmbert-1b`, `hingmbert-2b`, `hingroberta`. TRAINING: `none-train`, `denorm-att-train`,
`denorm-rule-train`. SEED: 1 to 5.

| Step | Command (`uv run python -m ...`) | Reads | Writes | GPU |
|---|---|---|---|---|
| 1 | `pipeline.swaps` | SentiMix dev and train, rafts | `dev/swaps.jsonl` `{swap, tweet_id, position, kind, before, after, text}` | no |
| 2 | `pipeline.denorm_train SEED` | SentiMix train, rafts | `train/denorm-att-train-sSEED.jsonl`, `train/denorm-rule-train-sSEED.jsonl` `{tweet_id, text}` | no |
| 3 | `pipeline.finetune MODEL TRAINING SEED` | SentiMix train, or `train/TRAINING-sSEED.jsonl` | `models/MODEL__TRAINING__sSEED/` | yes |
| 4 | `pipeline.tfidf` | SentiMix train and dev, `dev/swaps.jsonl` | `logs/word-tfidf__none-train.jsonl.gz`, `logs/character-tfidf__none-train.jsonl.gz` (peak 12.8 GiB of RAM, about 7 minutes) | no |
| 5 | `pipeline.score MODEL TRAINING SEED` | `models/MODEL__TRAINING__sSEED/`, SentiMix dev, `dev/swaps.jsonl` | `logs/MODEL__TRAINING__sSEED.jsonl.gz` | yes |
| 6 | `pipeline.layer_cosine` | the nine `none-train` models of H5, `dev/swaps.jsonl`, SentiMix dev | `logs/layer-cosine/MODEL__none-train__sSEED.parquet` | yes |
| 7 | `pipeline.tables` | the logs, the layer-cosine logs, `dev/swaps.jsonl`, SentiMix dev (gold), rafts (counts) | `pipeline.duckdb`, `tables.md` | no |
| 8 | `pipeline.figures` | `pipeline.duckdb` | `figures/h1_loss_by_kind.png`, `h2_ldr_by_edit_distance.png`, `h5_*.png` | no |

**Step 7's memory.** DuckDB runs with an 8 GB memory limit, 4 threads and at most 20 GB of spill. It is incremental:
the tables `swaps`, `loaded_logs`, `logged`, `outcomes` and `layer_cosine` are kept between runs, and each run loads
only the logs not yet in the database, one log at a time in its own transaction, so memory holds one log whatever the
number of runs. Every other table is rebuilt each time. A log whose row count differs from the one loaded stops the
step. To rebuild from nothing (a new swap list, a log scored again), delete `results/pipeline/pipeline.duckdb` and
its `.wal`. All logs load in about 6 minutes. The figures use `none-train` runs only.

**Inputs and logs.** Every input downloads itself on first use, from public sources: SentiMix (`RTT1/SentiMix`) and
the SM80 rafts (`hinglish-orthobench/sm80-rafts`) into `data/raw/`, and the base models from the Hugging Face Hub:
mmBERT-base (`jhu-clsp/mmBERT-base`), HingRoBERTa (`l3cube-pune/hing-roberta`), HingMBERT 1B
(`hinglish-orthobench/hing-mmbert-1b`) and HingMBERT 2B (ours) (`hinglish-orthobench/hing-mmbert`). What the pipeline
writes, the fine-tuned models, the scoring logs, the rebuilt swap list and train sets, the tables and figures (all but
the 40 H3 fine-tuned models and `pipeline.duckdb`), is also in the team's private Hugging Face dataset
`hinglish-orthobench/sentimix-swaps`, so a run can start part way. Everything in it can be rebuilt with the pipeline.
Team members: ask Matt to add you to the hinglish-orthobench organisation on Hugging Face, then
`pip install -U huggingface_hub` and `hf auth login`. These commands need that team access:

```
# dev swap list, train sets (40 MB)
hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "results/pipeline/dev/*" "results/pipeline/train/*" --local-dir .
gunzip results/pipeline/dev/swaps.jsonl.gz
# the 20 original-training fine-tuned encoders (24.6 GB), or one folder of results/pipeline/models/
hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "results/pipeline/models/*" --local-dir .
# all 62 logs and the nine H5 layer-cosine logs (3.2 GB): with these and the dev swap list, steps 7 and 8 run without a GPU
hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "results/pipeline/logs/*" --local-dir .
# the tables and figures as built (2 MB)
hf download hinglish-orthobench/sentimix-swaps --repo-type dataset --include "results/pipeline/tables.md" "results/pipeline/figures/*" --local-dir .
```

The H4 panel files are available from Matt or Shail.

## 9. Known differences from the earlier private runs

From a comparison with the earlier runs (its files are not in this repo), for the 20 original-training encoder runs at seeds 1 to 5:
- Natural and word-removed swaps matched on both sides reproduce the earlier runs: the same texts byte for byte, label scores within 1.7e-4,
  LD within 3.3e-4; 3 flips differ out of 5,005,020 natural pairs, all near-ties within 1e-6.
- Slots differ slightly: the pipeline excludes slots before a contraction and after a token ending in `#`, and
  includes 3 tweets the earlier runs skipped (25,315 slots in 2,784 tweets against 25,308 in 2,785).
- The TF-IDF baselines read the tokens joined by spaces, the earlier runs' input, so their outputs match the earlier runs.
- Rule-based swaps and random-letter draws differ from the earlier runs by design, the 40 denormalized-training runs
  are new, and none of them was compared.

## 10. Glossary

| Term | Meaning | Section |
|---|---|---|
| chosen label | highest label score | 6 |
| denormalization | inserting a variant spelling into a tweet | 3, 4 |
| denormalized train set | train with every slot respelled, natural or rule-based | 4 |
| dev set / test set | the 3,000-tweet SentiMix dev and test splits | 2 |
| edit distance | Levenshtein distance between old and new spelling | 6 |
| erasure | word removed and random letters | 3 |
| erasure LD | a slot's yardstick LD | 6 |
| flip, flip rate | chosen label changes; percent of swaps | 6 |
| kind of change | one of 13 | 3 |
| kind group | H5's natural, rule-based, random letters | 6 |
| label score | softmax output | 6 |
| LD | lead after minus lead before | 6 |
| LDR | Σ LD ÷ Σ erasure LD | 6 |
| lead | label score minus the best other | 6 |
| macro-F1, point | the metric; 0.01 macro-F1 | 6 |
| macro-F1 lost to one swap | expected-count macro-F1 drop | 6 |
| natural | another spelling from the word's raft | 3 |
| noise level | macro-F1 lost, mean over models | 6 |
| panel majority | the label most panelists gave | 7 |
| raft | Hindi word with its spellings | 2 |
| rule-based | output of one of the ten functions | 3 |
| run | model x training treatment x seed | 4 |
| seed | 1 to 5; head weights, training order, H3 train sets | 4 |
| slot | a swappable Hin-tagged token | 3 |
| SM80 | the 80% rule for rafts | 2 |
| swap | one slot respelled | 3 |
| training treatment | `none-train`, `denorm-att-train`, `denorm-rule-train` | 4 |
| word state, tweet state, cosine | H5's layer measures | 6 |

## 11. Credits

Charlie Chen: the word and character TF-IDF baselines. Matthew Gordy: the SM80 rafts, HingMBERT 1B and 2B, the
pipeline and the plan page. Medini Patil: the ten rule-based edit functions and the natural denormalization function.
Samruddhi Saoji: the natural normalization function. Shail Shah: the dataset loaders, the data-cleaning audit and the
panel analysis. Vaibhav Shah: the rule-based normalization function. Vraj Patel: the rule-based denormalization
function. Five Hindi-speaking panelists: the panel labels for H4.

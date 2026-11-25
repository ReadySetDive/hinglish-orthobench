"""H5, layer by layer: how close a fine-tuned model's states stay when one word of a tweet is respelled, in the three
models that differ only in Hinglish pretraining (mmBERT-base, HingMBERT 1B, HingMBERT 2B), none-train, seeds 1 to 3.
The raw cosines only: pipeline.tables averages them and pipeline.figures draws them. Needs a GPU.

The sample: 1,000 dev slots drawn with seed 544, always with the running example (dev tweet 35088, "kahan") among them,
and every swap at those slots except word removed, which leaves no word to compare. A slot's original tweet and its
swaps go through the model together. Between the original and each swap, at each layer, the cosine similarity of
    the word's state     the mean over the changed word's pieces, the punctuation around the word left out; each run
                         has its own pieces, however many the spelling splits into
    the tweet's state    the mean over all tokens
layer: 0 the embedding, 1 to 22 the transformer layers, 23 the final normalization.

Reads   results/pipeline/models/{mmbert-base,hingmbert-1b,hingmbert-2b}__none-train__s{1,2,3} (pipeline.finetune),
        results/pipeline/dev/swaps.jsonl, SentiMix dev
Writes  results/pipeline/logs/layer-cosine/MODEL__none-train__sSEED.parquet    {swap, layer, word_cosine, tweet_cosine}

  uv run python -m pipeline.layer_cosine
"""

import json
import os
import random

import duckdb
import pandas
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_sentimix
from pipeline.slots import text

MODELS = ["mmbert-base", "hingmbert-1b", "hingmbert-2b"]
SEEDS = [1, 2, 3]
SLOTS = 1000

torch.set_grad_enabled(False)
random.seed(544)
swaps = [swap for swap in map(json.loads, open("results/pipeline/dev/swaps.jsonl", encoding="utf-8"))
         if swap["kind"] != "word removed"]
swaps_at = {}
for swap in swaps:
    swaps_at.setdefault((swap["tweet_id"], swap["position"]), []).append(swap)
running_example, = {slot for slot, slot_swaps in swaps_at.items() if slot[0] == "35088" and slot_swaps[0]["before"] == "kahan"}
sample = [running_example] + random.sample([slot for slot in swaps_at if slot != running_example], SLOTS - 1)
original_of = {tweet["id"]: text(tweet["toks"]) for tweet in load_sentimix("dev")}


def word_span(tweet_text, other_text, word):
    """Where in tweet_text the word is, inside the one space-separated chunk that differs from other_text: a chunk can
    hold punctuation around the word ("re…")."""
    chunks, other_chunks = tweet_text.split(" "), other_text.split(" ")
    changed, = [index for index, pair in enumerate(zip(chunks, other_chunks)) if pair[0] != pair[1]]
    start = len(" ".join(chunks[:changed])) + (changed > 0) + chunks[changed].lower().index(word)
    return start, start + len(word)


def word_and_tweet_states(tweet_texts, word_spans):
    """The word's and the tweet's states of each text at each layer: two tensors of texts x layers x hidden size."""
    encoded = tokenizer(tweet_texts, padding="longest", return_offsets_mapping=True, return_tensors="pt")
    piece_starts, piece_ends = encoded.pop("offset_mapping").unbind(-1)
    word_starts, word_ends = torch.tensor(word_spans)[:, :, None].unbind(1)
    # special tokens and padding have an empty span, so they never count as pieces of the word
    in_word = (piece_starts < word_ends) & (piece_ends > word_starts) & (piece_ends > piece_starts)
    layer_outputs.clear()
    classifier(**encoded.to("cuda"))
    states = torch.stack(layer_outputs, 1)
    return [(states * pieces[:, None, :, None]).sum(2) / pieces.sum(1)[:, None, None]
            for pieces in (in_word.to("cuda"), encoded["attention_mask"])]


os.makedirs("results/pipeline/logs/layer-cosine", exist_ok=True)
for model in MODELS:
    for seed in SEEDS:
        run = f"{model}__none-train__s{seed}"
        assert os.path.isdir(f"results/pipeline/models/{run}"), f"results/pipeline/models/{run} missing: run pipeline.finetune first"
        tokenizer = AutoTokenizer.from_pretrained(f"results/pipeline/models/{run}")
        classifier = AutoModelForSequenceClassification.from_pretrained(f"results/pipeline/models/{run}").to("cuda").eval()
        layer_outputs = []
        for layer in [classifier.model.embeddings, *classifier.model.layers, classifier.model.final_norm]:
            layer.register_forward_hook(lambda module, inputs, output: layer_outputs.append(output))

        rows = []
        for slot in sample:
            original, slot_swaps = original_of[slot[0]], swaps_at[slot]
            word_states, tweet_states = word_and_tweet_states(
                [original] + [swap["text"] for swap in slot_swaps],
                [word_span(original, slot_swaps[0]["text"], slot_swaps[0]["before"])]
                + [word_span(swap["text"], original, swap["after"]) for swap in slot_swaps])
            word_cosines = torch.cosine_similarity(word_states[1:], word_states[:1], dim=-1).tolist()
            tweet_cosines = torch.cosine_similarity(tweet_states[1:], tweet_states[:1], dim=-1).tolist()
            rows += [(swap["swap"], layer, word_cosine, tweet_cosine)
                     for swap, word_layers, tweet_layers in zip(slot_swaps, word_cosines, tweet_cosines)
                     for layer, (word_cosine, tweet_cosine) in enumerate(zip(word_layers, tweet_layers))]

        log = pandas.DataFrame(rows, columns=["swap", "layer", "word_cosine", "tweet_cosine"])
        # the cosines were float32 on the GPU, so FLOAT keeps them whole
        duckdb.sql(f"""COPY (SELECT swap, layer::TINYINT AS layer, word_cosine::FLOAT AS word_cosine,
                                    tweet_cosine::FLOAT AS tweet_cosine FROM log)
                     TO 'results/pipeline/logs/layer-cosine/{run}.parquet'""")
        print(f"{run}: {log['swap'].nunique()} swaps at {len(sample)} slots")

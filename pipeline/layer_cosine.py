"""H5: layer by layer, how close a fine-tuned model's states stay when one word of a tweet is respelled. One chart per
swap, three models that differ only in Hinglish pretraining: mmBERT-base, HingMBERT 1B, HingMBERT 2B (none-train, seed 1).

The original tweet and its swap each go through the model. Between the two runs, the cosine similarity of
    the word's state     the mean over the changed word's pieces
    the tweet's state    the mean over all tokens
after the embedding (0), after each of the 22 layers, and after the final normalization ("norm"). Needs a GPU.

Reads   results/pipeline/models/{mmbert-base,hingmbert-1b,hingmbert-2b}__none-train__s1, results/pipeline/dev/swaps.jsonl,
        SentiMix dev
Writes  results/pipeline/figures/layer-cosine/SWAP_TWEETID_BEFORE_AFTER.png

  uv run python -m pipeline.layer_cosine SWAP...        SWAP: swap ids from swaps.jsonl, a respelling (not word removed)
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_sentimix
from pipeline.slots import text

MODELS = {"mmBERT-base": "mmbert-base",
          "HingMBERT 1B": "hingmbert-1b",
          "HingMBERT 2B": "hingmbert-2b"}
COLORS = ("tab:gray", "tab:orange", "tab:blue")

torch.set_grad_enabled(False)
wanted = {int(swap) for swap in sys.argv[1:]}
swaps = [swap for swap in map(json.loads, open("results/pipeline/dev/swaps.jsonl", encoding="utf-8")) if swap["swap"] in wanted]
assert len(swaps) == len(wanted), f"swap ids not in swaps.jsonl: {wanted - {swap['swap'] for swap in swaps}}"
original_of = {tweet["id"]: text(tweet["toks"]) for tweet in load_sentimix("dev")}
# The three models share mmBERT-base's tokenizer.
tokenizer = AutoTokenizer.from_pretrained("results/pipeline/models/mmbert-base__none-train__s1")


def encode_marking_word(tweet_text, other_text):
    """The tweet's tokens, and which of them are pieces of the one word that differs from other_text."""
    words, other_words = tweet_text.split(" "), other_text.split(" ")
    changed, = [index for index, pair in enumerate(zip(words, other_words)) if pair[0] != pair[1]]
    word_start = len(" ".join(words[:changed])) + (changed > 0)
    word_end = word_start + len(words[changed])
    encoded = tokenizer(tweet_text, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0]
    # special tokens have an empty span, so they never count as pieces of the word
    in_word = (offsets[:, 0] < word_end) & (offsets[:, 1] > word_start) & (offsets[:, 1] > offsets[:, 0])
    return encoded, in_word


def word_and_tweet_states(classifier, tweet_text, other_text):
    """The word's and the tweet's states after the embedding, each layer and the final normalization."""
    encoded, in_word = encode_marking_word(tweet_text, other_text)
    last_layer = {}
    # the model gives the last layer's output only after the final normalization, so the raw one is caught on its way out
    hook = classifier.model.layers[-1].register_forward_hook(lambda module, inputs, output: last_layer.update(raw=output))
    output = classifier(**encoded.to("cuda"), output_hidden_states=True)
    hook.remove()
    raw_last = last_layer["raw"][0] if isinstance(last_layer["raw"], tuple) else last_layer["raw"]
    *raw_layers, normalized = output.hidden_states
    states = torch.stack(raw_layers + [raw_last, normalized])[:, 0]
    return states[:, in_word].mean(1), states.mean(1)


cosines = {}
for name, model in MODELS.items():
    model_dir = f"results/pipeline/models/{model}__none-train__s1"
    assert os.path.isdir(model_dir), f"{model_dir} missing: run pipeline.finetune first"
    classifier = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cuda").eval()
    for swap in swaps:
        original = original_of[swap["tweet_id"]]
        word_before, tweet_before = word_and_tweet_states(classifier, original, swap["text"])
        word_after, tweet_after = word_and_tweet_states(classifier, swap["text"], original)
        cosines[name, swap["swap"]] = (torch.cosine_similarity(word_before, word_after).cpu(),
                                       torch.cosine_similarity(tweet_before, tweet_after).cpu())

os.makedirs("results/pipeline/figures/layer-cosine", exist_ok=True)
for swap in swaps:
    plt.figure(figsize=(10, 5))
    for name, color in zip(MODELS, COLORS):
        word_cosine, tweet_cosine = cosines[name, swap["swap"]]
        plt.plot(word_cosine, color=color, marker="o", markersize=3, label=f"{name}: the changed word")
        plt.plot(tweet_cosine, color=color, linestyle=":", marker="o", markersize=3, label=f"{name}: the whole tweet")
    stages = [str(layer) for layer in range(len(word_cosine) - 1)] + ["norm"]
    plt.xticks(range(len(stages)), stages, fontsize=8)
    plt.xlabel("layer (0 is the embedding), then the final normalization")
    plt.ylabel("cosine similarity, original vs swap")
    plt.title(f'Dev tweet {swap["tweet_id"]}: "{swap["before"]}" to "{swap["after"]}" ({swap["kind"]})\n'
              "solid: mean over the word's pieces; dotted: mean over all tokens", fontsize=10)
    # from 0, or lower when a line dips below it, so no point is cut off
    lowest = min(cosine.min().item() for name in MODELS for cosine in cosines[name, swap["swap"]])
    plt.ylim(min(0, lowest - 0.02), 1.02)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'results/pipeline/figures/layer-cosine/{swap["swap"]}_{swap["tweet_id"]}_{swap["before"]}_{swap["after"]}.png', dpi=150)
    plt.close()

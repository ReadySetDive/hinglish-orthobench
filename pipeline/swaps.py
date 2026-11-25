"""The dev swap list: every slot of SentiMix dev, respelled one at a time, every kind of change at the same slots.

natural         one swap per other spelling in the word's raft
rule-based      each of Medini's ten noise_* functions (variants/spelling_noise.py) called 100 times on the word;
                the first 10 distinct respellings that differ from the word are kept (fewer where the function has fewer)
erasure probes  "word removed": the word taken out, the punctuation around it kept; "random letters": 16 draws of the
                word's length, letters weighted by their frequency in train's Hin-tagged tokens, never the word, a
                spelling of the slot's other swaps, or an earlier draw
`random` (also what variants/spelling_noise.py draws from) is seeded once, below.

Reads   SentiMix dev and train (data.load_sentimix), data/raw/sm80/rafts.json
Writes  results/pipeline/dev/swaps.jsonl    {swap, tweet_id, position, kind, before, after, text}
            kind: "natural", a function name (noise_insertion, ...), "word removed" or "random letters";
            after is "" for word removed

  uv run python -m pipeline.swaps
"""

import inspect
import json
import os
import random
import string
from collections import Counter

from data import load_sentimix
from pipeline.slots import raft_mates, respelled_text, slots, text, word_of
from variants import spelling_noise

CALLS = 100     # enough calls that a function with 10 or more possible respellings of a word finds 10
PER_FUNCTION = 10
DRAWS = 16
NOISE_FUNCTIONS = [function for name, function in inspect.getmembers(spelling_noise, inspect.isfunction)
                   if name.startswith("noise_")]
assert len(NOISE_FUNCTIONS) == 10

random.seed(544)
letter_counts = Counter(letter
                        for tweet in load_sentimix("train")
                        for token, tag in zip(tweet["toks"], tweet["tags"]) if tag == "Hin"
                        for letter in token.lower() if letter in string.ascii_lowercase)
letters, letter_weights = zip(*letter_counts.items())

swaps = []
for tweet in load_sentimix("dev"):
    toks = tweet["toks"]
    for position in slots(tweet):
        word = word_of(toks[position])
        changes = [("natural", mate) for mate in raft_mates[word]]
        for noise in NOISE_FUNCTIONS:
            respellings = [after for after in dict.fromkeys(noise(word) for _ in range(CALLS)) if after != word]
            changes += [(noise.__name__, after) for after in respellings[:PER_FUNCTION]]
        changes = [(kind, after, respelled_text(toks, {position: after})) for kind, after in changes]

        leftover = toks[position].replace(toks[position].strip(string.punctuation), "", 1)
        changes.append(("word removed", "", text(toks[:position] + ([leftover] if leftover else []) + toks[position + 1:])))

        used = {word} | {after for _, after, _ in changes if len(after) == len(word)}
        # a one-letter word has fewer than 16 unused one-letter strings
        draws = min(DRAWS, len(letters) ** len(word) - len(used))
        drawn = []
        while len(drawn) < draws:
            after = "".join(random.choices(letters, weights=letter_weights, k=len(word)))
            if after not in used and after not in drawn:
                drawn.append(after)
        changes += [("random letters", after, respelled_text(toks, {position: after})) for after in drawn]

        for kind, after, swapped_text in changes:
            swaps.append({"swap": len(swaps),
                          "tweet_id": tweet["id"],
                          "position": position,
                          "kind": kind,
                          "before": word,
                          "after": after,
                          "text": swapped_text})

os.makedirs("results/pipeline/dev", exist_ok=True)
with open("results/pipeline/dev/swaps.jsonl", "w", encoding="utf-8", newline="\n") as swaps_file:
    swaps_file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in swaps)
print(f"{len({(row['tweet_id'], row['position']) for row in swaps})} slots in {len({row['tweet_id'] for row in swaps})} tweets")
print(dict(Counter(row["kind"] for row in swaps)))

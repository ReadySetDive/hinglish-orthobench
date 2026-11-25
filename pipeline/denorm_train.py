"""The two denormalized train sets of one seed (H3): every slot of every SentiMix train tweet respelled at once, so the
two sets change the same slots and differ only in what each word becomes.

denorm-att-train    natural: a uniform draw from the raft's other spellings
denorm-rule-train   rule-based: Medini's denormalization_rule_based_union (one random applicable edit)
`random` (also what variants/spelling_noise.py draws from) is seeded once with the seed. Tweets without a slot keep their text.

Reads   SentiMix train (data.load_sentimix), data/raw/sm80/rafts.json
Writes  results/pipeline/train/denorm-att-train-sSEED.jsonl, denorm-rule-train-sSEED.jsonl    {tweet_id, text}
            every train tweet; what pipeline.finetune trains on with the same seed

  uv run python -m pipeline.denorm_train SEED          SEED: 1 to 5
"""

import json
import os
import random
import sys

from data import load_sentimix
from pipeline.slots import raft_mates, respelled_text, slots, word_of
from variants.spelling_noise import denormalization_rule_based_union

seed = int(sys.argv[1])
random.seed(seed)
train = load_sentimix("train")
os.makedirs("results/pipeline/train", exist_ok=True)
for training, respelling in (("denorm-att-train", lambda word: random.choice(raft_mates[word])),
                             ("denorm-rule-train", denormalization_rule_based_union)):
    slots_changed = 0
    with open(f"results/pipeline/train/{training}-s{seed}.jsonl", "w", encoding="utf-8", newline="\n") as train_file:
        for tweet in train:
            words = {position: word_of(tweet["toks"][position]) for position in slots(tweet)}
            spellings = {position: respelling(word) for position, word in words.items()}
            slots_changed += sum(spellings[position] != word for position, word in words.items())
            train_file.write(json.dumps({"tweet_id": tweet["id"], "text": respelled_text(tweet["toks"], spellings)},
                                        ensure_ascii=False) + "\n")
    print(f"{training} s{seed}: {slots_changed} slots changed of {sum(len(slots(tweet)) for tweet in train)}")

"""Score every original dev tweet and every dev swap with one fine-tuned encoder: the raw logits only. Needs a GPU.

Reads   results/pipeline/models/MODEL__TRAINING__sSEED (pipeline.finetune), SentiMix dev, results/pipeline/dev/swaps.jsonl
Writes  results/pipeline/logs/MODEL__TRAINING__sSEED.jsonl.gz
            {tweet_id, swap, logits}: swap is null for the original tweet; logits are [negative, neutral, positive]

  uv run python -m pipeline.score MODEL TRAINING SEED
"""

import gzip
import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import LABELS, load_sentimix
from pipeline.slots import MAX_LEN, text

BATCH = 512

run = f"{sys.argv[1]}__{sys.argv[2]}__s{int(sys.argv[3])}"
assert os.path.isdir(f"results/pipeline/models/{run}"), f"results/pipeline/models/{run} missing: run pipeline.finetune first"
tokenizer = AutoTokenizer.from_pretrained(f"results/pipeline/models/{run}")
model = AutoModelForSequenceClassification.from_pretrained(f"results/pipeline/models/{run}").to("cuda").eval()
assert [model.config.id2label[index] for index in range(len(LABELS))] == list(LABELS)


@torch.no_grad()
def logits_of(tweet_texts):
    # Shortest first, so batches pad little. Identical texts (a natural and a rule-based swap can coincide) run once.
    unique = sorted(set(tweet_texts), key=len)
    logits = {}
    for start in range(0, len(unique), BATCH):
        batch = unique[start:start + BATCH]
        encoded = tokenizer(batch, truncation=True, max_length=MAX_LEN, padding="longest", return_tensors="pt").to("cuda")
        logits |= zip(batch, model(**encoded).logits.float().cpu().tolist())
    return [logits[tweet_text] for tweet_text in tweet_texts]


dev = load_sentimix("dev")
swaps = [json.loads(line) for line in open("results/pipeline/dev/swaps.jsonl", encoding="utf-8")]
originals = logits_of([text(tweet["toks"]) for tweet in dev])
swapped = logits_of([swap["text"] for swap in swaps])
os.makedirs("results/pipeline/logs", exist_ok=True)
with gzip.open(f"results/pipeline/logs/{run}.jsonl.gz", "wt", encoding="utf-8", newline="\n") as log:
    log.writelines(json.dumps({"tweet_id": tweet["id"], "swap": None, "logits": logits}) + "\n"
                   for tweet, logits in zip(dev, originals))
    log.writelines(json.dumps({"tweet_id": swap["tweet_id"], "swap": swap["swap"], "logits": logits}) + "\n"
                   for swap, logits in zip(swaps, swapped))
print(f"{run}: {len(dev)} original dev tweets and {len(swaps)} swaps scored")

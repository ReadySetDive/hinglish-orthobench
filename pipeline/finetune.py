"""Fine-tune one encoder on one training treatment with one seed, for SentiMix 3-way sentiment: a fresh classification
head, full fine-tuning, 3 epochs, batch 32, linear schedule with warmup over the first 10% of steps, weight decay 0.01,
the model after the last epoch kept. Dev and test are never read here. Needs a GPU.

MODEL           model            base checkpoint                    learning rate
mmbert-base     mmBERT-base      jhu-clsp/mmBERT-base               5e-5
hingmbert-1b    HingMBERT 1B     models/weights/hingmbert-1b        5e-5
hingmbert-2b    HingMBERT 2B     hinglish-orthobench/hing-mmbert    5e-5
hingroberta     HingRoBERTa      l3cube-pune/hing-roberta           2e-5
HingMBERT 1B and 2B are mmBERT-base with MLM on ~1B and ~2B tokens of L3Cube-HingCorpus; HingMBERT 2B = HingMBERT (ours).

TRAINING        none-train (the original train set), denorm-att-train or denorm-rule-train (from pipeline.denorm_train,
                the set of the same seed)

Reads   SentiMix train; for a denorm-*-train, results/pipeline/train/TRAINING-sSEED.jsonl
Writes  results/pipeline/models/MODEL__TRAINING__sSEED/    weights and tokenizer

  uv run python -m pipeline.finetune MODEL TRAINING SEED
"""

import json
import os
import sys

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data import LABELS, load_sentimix
from pipeline.slots import MAX_LEN, text

MODELS = {"mmbert-base": ("jhu-clsp/mmBERT-base", 5e-5),
          "hingmbert-1b": ("models/weights/hingmbert-1b", 5e-5),
          "hingmbert-2b": ("hinglish-orthobench/hing-mmbert", 5e-5),
          "hingroberta": ("l3cube-pune/hing-roberta", 2e-5)}

model_name, training, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
checkpoint, learning_rate = MODELS[model_name]
assert model_name != "hingmbert-1b" or os.path.isdir(checkpoint), f"{checkpoint} missing: fetch it from hinglish-orthobench/sentimix-swaps"

train = load_sentimix("train")
if training == "none-train":
    texts = {tweet["id"]: text(tweet["toks"]) for tweet in train}
else:
    texts = {row["tweet_id"]: row["text"]
             for row in map(json.loads, open(f"results/pipeline/train/{training}-s{seed}.jsonl", encoding="utf-8"))}
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
examples = [dict(tokenizer(texts[tweet["id"]], truncation=True, max_length=MAX_LEN)) | {"label": LABELS.index(tweet["label"])}
            for tweet in train]

set_seed(seed)     # before the model is built: the seed also draws the head's initial weights
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id={label: index for index, label in enumerate(LABELS)},
    dtype=torch.float32,    # float32 weights; bf16 only in the forward pass
)
model_dir = f"results/pipeline/models/{model_name}__{training}__s{seed}"
arguments = TrainingArguments(
    output_dir=model_dir,
    learning_rate=learning_rate,
    num_train_epochs=3,
    per_device_train_batch_size=32,
    warmup_steps=0.1,   # below 1, transformers reads warmup_steps as a share of all steps
    weight_decay=0.01,
    lr_scheduler_type="linear",
    save_strategy="no",
    bf16=True,
    seed=seed,
    report_to="none",
)
Trainer(model=model, args=arguments, train_dataset=examples, data_collator=DataCollatorWithPadding(tokenizer)).train()
model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)

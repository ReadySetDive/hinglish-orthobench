"""What every model in the benchmark looks like to the harness, and where the encoders come from. @matt.

The encoders are Hugging Face Hub ids: from_pretrained downloads them on first use and caches them after.
Hing-mmBERT is ours; models/hingmmbert/ has the code that trained it, run by hand, never by the harness.
"""

import math
from typing import Protocol

import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from data import LABELS  # predict_proba columns are in this order

HUB = {"hingbert": "l3cube-pune/hing-bert", "hingroberta": "l3cube-pune/hing-roberta",
       "mmbert": "jhu-clsp/mmBERT-base", "hingmmbert": "hinglish-orthobench/hing-mmbert"}


class Classifier(Protocol):
    """The three methods models/tfidf.py documents. Fine-tuned encoders implement the same three."""

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None): ...

    def predict(self, texts: list[str]) -> list[str]: ...

    def predict_proba(self, texts: list[str]): ...


# TODO: transformers.Trainer covers the warmup schedule, bf16 and best-epoch selection; would cut ~30 lines here.
# Check it still reproduces HingRoBERTa raw-train dev macro-F1 0.679 (seed 544) before swapping.
class Transformer(Classifier):
    """Fine-tunes a whole HUB encoder plus a fresh classification head. The class attributes are the recipe behind
    every number so far; change one per instance or in a subclass. Weights stay in memory, nothing is saved."""

    LR = {"hingbert": 2e-5, "hingroberta": 2e-5, "mmbert": 5e-5, "hingmmbert": 5e-5}  # peak learning rate per model
    epochs = 3
    batch_size = 32
    max_len = 128            # tokens; longer tweets are cut
    warmup = 0.1             # share of all steps spent warming up, then linear decay to 0
    weight_decay = 0.01
    eval_batch_size = 128

    def __init__(self, name: str, seed: int = 544):
        self.name, self.seed = name, seed
        self.lr = self.LR[name]
        self.device = "cuda" if torch.cuda.device_count() else "cpu"
        self.bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported()

    def fit(self, texts: list[str], labels: list[str],
            dev_texts: list[str] | None = None, dev_labels: list[str] | None = None):
        """Train for `epochs`; with dev, keep the epoch with the best dev macro-F1."""
        set_seed(self.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(HUB[self.name])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            HUB[self.name], num_labels=len(LABELS), dtype=torch.float32).to(self.device)

        total_steps = self.epochs * math.ceil(len(texts) / self.batch_size)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        schedule = get_linear_schedule_with_warmup(optimizer, int(self.warmup * total_steps), total_steps)

        best_f1, best_weights = -1.0, None
        for epoch in range(self.epochs):
            self._train_one_epoch(texts, labels, optimizer, schedule)
            if dev_texts is None:
                continue
            f1 = f1_score(dev_labels, self.predict(dev_texts), average="macro")
            if f1 > best_f1:
                best_f1, best_weights = f1, {k: v.cpu().clone() for k, v in self.model.state_dict().items()}  # in RAM, not on the GPU
        if best_weights is not None:
            self.model.load_state_dict(best_weights)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def predict_proba(self, texts: list[str]):
        self.model.eval()
        probs = []
        with torch.no_grad(), torch.autocast(self.device, torch.bfloat16, enabled=self.bf16):
            for start in range(0, len(texts), self.eval_batch_size):
                logits = self.model(**self._tokenize(texts[start:start + self.eval_batch_size])).logits
                probs.append(logits.float().softmax(dim=-1).cpu())
        return torch.cat(probs).numpy()

    def _train_one_epoch(self, texts, labels, optimizer, schedule):
        self.model.train()
        order = torch.randperm(len(texts)).tolist()
        for start in range(0, len(texts), self.batch_size):
            batch = order[start:start + self.batch_size]
            inputs = self._tokenize([texts[i] for i in batch])
            targets = torch.tensor([LABELS.index(labels[i]) for i in batch], device=self.device)
            with torch.autocast(self.device, torch.bfloat16, enabled=self.bf16):
                loss = self.model(**inputs, labels=targets).loss
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()

    def _tokenize(self, texts: list[str]):
        return self.tokenizer(texts, truncation=True, max_length=self.max_len, padding=True,
                              return_tensors="pt").to(self.device)

# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["transformers>=4.56", "torch", "accelerate", "datasets", "scikit-learn", "numpy"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Continued masked-LM pretraining of an encoder on L3Cube-HingCorpus (HingmmBERT pilot).

Streams the corpus straight out of the .tar.gz (never extracted). The train file is already
shuffled, so its first N tokens are a random sample. Tweets are tokenized, joined with
[SEP] and packed into full 512-token sequences, so no compute goes to padding.

The corpus is used unfiltered, exactly as HingBERT saw it, so the two models get the same data.
Contamination is handled at evaluation time instead: score every model on the full test set
and on the clean subset from contamination.csv (see NOTES.md).

Settings follow HingBERT's recipe where it makes sense (batch 64 sequences, 15% masking) and
domain-adaptive pretraining practice elsewhere (lr 5e-5, 6% warmup). 15%, not mmBERT's 30%:
30% was only its first phase; the released model finished at 5% (arXiv 2509.06888), and
15% matches HingBERT, so the mask rate isn't a confound in the comparison.

--benchmark-minutes M stops after M minutes and prints measured tokens/s plus projected
hours and SU for each token budget. Same code path as the real run.

Usage:
  uv run embeddings/pretrain_mlm.py --corpus <HingCorpus .tar.gz> --benchmark-minutes 12
  uv run embeddings/pretrain_mlm.py --corpus <...> --tokens 500M --save-at 100M,200M,500M
  ... --stop-after-minutes 100     chunked: save a resumable checkpoint and exit; the same command resumes

WSD schedule (sweep / 2B run, docs/hingmmbert-pretrain-hparams.md):
  ... --schedule wsd --lr 1.5e-4 --warmup-tokens 20M --stable-tokens 100M --decay-tokens 20M \
      --mlm-prob 0.15 --decay-mlm-prob 0.15 --doc-mask --run sweep-lr1.5e-4
  Warmup is a fixed token count (the same as the 2B run's), then the LR is constant, then 1-sqrt decay to
  2% of peak over --decay-tokens. The full trainer state at the end of the stable phase is copied to
  <run>/stable-<S>M, so a longer run can continue from it: --init-from <run>/stable-100M --stable-tokens 1.9B.
  --decay-mlm-prob changes the mask rate for the decay phase (30% -> 15%). --doc-mask stops packed tweets
  attending to each other (block-diagonal attention + per-tweet positions; ModernBERT only).
  Held-out MLM loss at a FIXED 15% mask (same masked positions for every run, from the corpus's own
  concatenated_validation.txt) is written to <run>/eval.json at the branch point and at the end;
  --eval-only <model dir> scores an existing checkpoint the same way.
Checkpoints go to $KEEP_DIR/<run>/tok-<N> (or results/pretrain/<run>/), each loadable by finetune.py.
Resumable trainer state (weights + optimizer + schedule + corpus position) goes to $CKPT_ROOT
(or results/pretrain/<run>/trainer/); DONE appears in $KEEP_DIR/<run>/ when the run is complete.
"""

import argparse
import json
import math
import os
import re
import shutil
import tarfile
import time
from pathlib import Path

import torch
from torch.utils.data import IterableDataset
from transformers import (AutoConfig, AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

HERE = Path(__file__).resolve().parent
START = time.time()                               # --stop-after-minutes counts from process start (model load included)
SU_PER_MIN = 20                                   # 1 A40/A100/L40S + 4 CPU + 32 GB (carc_wiki.md section 7)

def parse_tokens(s: str) -> int:
    m = re.fullmatch(r"([\d.]+)\s*([kKmMbB]?)", s.strip())
    if not m:
        raise argparse.ArgumentTypeError(f"bad token count {s!r} (use e.g. 500M, 1.2B)")
    return int(float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m.group(2).lower()])


def corpus_lines(path: Path, member: str, skip: int = 0):
    """Yields (line number, text). The first `skip` lines are read but not decoded (fast resume)."""
    with tarfile.open(path, "r:*") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(member):
                raw = tar.extractfile(m)
                assert raw
                for i, line in enumerate(raw):
                    if i >= skip:
                        yield i, line.decode("utf-8", errors="replace").strip()
                return
    raise SystemExit(f"{member} not found in {path}")


class PackedCorpus(IterableDataset):
    """Yields {"input_ids": [seq_len]} blocks of packed tweets.

    progress["lines"] is how many corpus lines have been consumed; it's recorded for each
    resumable checkpoint, and a resumed run skips that many lines (first pass only). Skipping
    loses at most the unyielded tail of one 1024-line batch plus the loader's one-batch
    lookahead, about one optimizer step of data; nothing is ever repeated.
    """

    def __init__(self, path, member, tok, seq_len, skip_lines=0, progress=None, doc_ids=False, max_lines=None):
        self.path, self.member, self.tok, self.seq_len, self.skip = path, member, tok, seq_len, skip_lines
        self.progress = progress if progress is not None else {}
        self.doc_ids, self.max_lines = doc_ids, max_lines

    def __iter__(self):
        buf, docs, batch, doc = [], [], [], 0
        sep, cls = self.tok.sep_token_id, self.tok.cls_token_id
        skip, self.skip = self.skip, 0                    # if the corpus runs out, the next pass starts at line 0
        for i, line in corpus_lines(self.path, self.member, skip):
            last = bool(self.max_lines) and i == self.max_lines - 1
            if self.max_lines and i >= self.max_lines:
                return
            if len(line) >= 3:
                batch.append(line)
            if len(batch) < 1024 and not last:            # the held-out set flushes its final partial batch
                continue
            for ids in self.tok(batch, add_special_tokens=False)["input_ids"]:
                buf.extend(ids + [sep])
                docs.extend([doc] * (len(ids) + 1))       # each tweet (with its [SEP]) gets its own document id
                doc += 1
            batch = []
            self.progress["lines"] = i + 1
            while len(buf) >= self.seq_len - 1:
                ex = {"input_ids": [cls] + buf[:self.seq_len - 1]}
                if self.doc_ids:                          # [CLS] joins the first tweet; a tweet cut at the block
                    ex["doc_ids"] = docs[:1] + docs[:self.seq_len - 1]   # edge continues as its own doc next block
                yield ex
                buf, docs = buf[self.seq_len - 1:], docs[self.seq_len - 1:]


def doc_attention(doc_ids: torch.Tensor, window: int | None):
    """Block-diagonal attention (True = may attend) so packed tweets can't see each other, plus positions that
    restart at 0 for each tweet. Returns ModernBERT's per-layer-type mask dict and position_ids."""
    same = doc_ids[:, :, None] == doc_ids[:, None, :]                       # [B, L, L]
    idx = torch.arange(doc_ids.shape[1], device=doc_ids.device)
    local = (idx[:, None] - idx[None, :]).abs() <= window if window else torch.ones_like(same[0])
    starts = torch.cat([torch.ones_like(doc_ids[:, :1], dtype=torch.bool), doc_ids[:, 1:] != doc_ids[:, :-1]], 1)
    first = torch.cummax(torch.where(starts, idx.expand_as(doc_ids), torch.zeros_like(doc_ids)), 1).values
    masks = {"full_attention": same[:, None], "sliding_attention": (same & local)[:, None]}
    return masks, idx - first


class DocMaskCollator:
    """MLM masking (mask rate adjustable mid-run) plus, with doc_ids, per-tweet attention masks."""

    def __init__(self, tok, mlm_prob, window):
        self.mlm = DataCollatorForLanguageModeling(tok, mlm_probability=mlm_prob)
        self.window = window

    def __call__(self, examples):
        docs = [e.pop("doc_ids") for e in examples] if "doc_ids" in examples[0] else None
        batch = self.mlm(examples)
        if docs is not None:
            batch["attention_mask"], batch["position_ids"] = doc_attention(torch.tensor(docs), self.window)
        return batch


def wsd_factor(step, tps, warmup, stable, decay, floor=0.02):
    """LR multiplier at an optimizer step: linear warmup over `warmup` tokens, constant to `stable` tokens,
    then 1-sqrt decay to `floor` over `decay` tokens (ModernBERT/mmBERT style)."""
    t = step * tps
    if t < warmup:
        return max(t / warmup, 1e-3)
    if t < stable:
        return 1.0
    x = min((t - stable) / decay, 1.0) if decay else 1.0
    return floor + (1 - floor) * (1 - math.sqrt(x))


class WSDTrainer(Trainer):
    def __init__(self, *a, wsd=None, **kw):
        super().__init__(*a, **kw)
        self.wsd = wsd

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.wsd is None:
            return super().create_scheduler(num_training_steps, optimizer)
        if self.lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer or self.optimizer, lambda s: wsd_factor(s, **self.wsd))
        return self.lr_scheduler


@torch.no_grad()
def heldout_loss(model, tok, args, cache_dir: Path):
    """MLM loss on the first --eval-lines lines of HingCorpus's concatenated_validation.txt, at a fixed 15% mask
    with fixed positions (seeded), so every checkpoint is scored on exactly the same masked tokens."""
    cache = cache_dir / f"heldout_{re.sub(r'[^A-Za-z0-9_.-]', '_', tok.name_or_path)[-60:]}_{args.eval_lines}_{args.seq_len}.pt"
    if cache.exists():
        data = torch.load(cache)
    else:
        rows = list(PackedCorpus(args.corpus, "concatenated_validation.txt", tok, args.seq_len, doc_ids=True,
                                 max_lines=args.eval_lines))
        if not rows:
            raise SystemExit(f"--eval-lines {args.eval_lines} gave no full {args.seq_len}-token sequence")
        ids = torch.tensor([r["input_ids"] for r in rows])
        docs = torch.tensor([r["doc_ids"] for r in rows])
        g = torch.Generator().manual_seed(544)
        special = torch.isin(ids, torch.tensor(tok.all_special_ids))
        pick = (torch.rand(ids.shape, generator=g) < 0.15) & ~special
        labels = torch.where(pick, ids, torch.full_like(ids, -100))
        r = torch.rand(ids.shape, generator=g)
        inp = ids.clone()
        inp[pick & (r < 0.8)] = tok.mask_token_id
        rand_tok = torch.randint(len(tok), ids.shape, generator=g)
        swap = pick & (r >= 0.8) & (r < 0.9)
        inp[swap] = rand_tok[swap]
        data = {"input_ids": inp, "labels": labels, "doc_ids": docs}
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")   # parallel sweep jobs may build it at once
        torch.save(data, tmp)
        os.replace(tmp, cache)
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    window = getattr(model.config, "sliding_window", None)
    total, n = 0.0, 0
    for i in range(0, len(data["input_ids"]), 16):
        b = {k: v[i:i + 16].to(dev) for k, v in data.items()}
        kw = {}
        if args.doc_mask:
            kw["attention_mask"], kw["position_ids"] = doc_attention(b["doc_ids"], window)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(input_ids=b["input_ids"], labels=b["labels"], **kw)
        k = int((b["labels"] != -100).sum())
        total, n = total + float(out.loss) * k, n + k
    model.train(was_training)
    return {"heldout_mlm_loss": round(total / n, 5), "masked_tokens": n, "sequences": len(data["input_ids"])}


class Meter(TrainerCallback):
    """Logs tokens/s, saves at token milestones, stops at the benchmark or --stop-after-minutes
    limit, and records the corpus position next to each resumable checkpoint."""

    def __init__(self, tokens_per_step, args, model_out, tok, progress, collator=None, stable_steps=None):
        self.tps, self.args, self.out, self.tok, self.progress = tokens_per_step, args, model_out, tok, progress
        self.collator, self.stable_steps = collator, stable_steps
        self.t0 = self.warm_t = None
        self.warm_step = self.local_steps = 0
        self.save_at = sorted(args.save_at)
        self.result = {}

    def set_mask_rate(self, step):
        if self.collator is not None and self.stable_steps is not None:
            p = self.args.decay_mlm_prob if step >= self.stable_steps else self.args.mlm_prob
            if self.collator.mlm.mlm_probability != p:
                self.collator.mlm.mlm_probability = p
                print(f"step {step}: mask rate now {p}", flush=True)

    def on_train_begin(self, targs, state, control, **kw):
        self.set_mask_rate(state.global_step)             # a run resumed inside the decay phase
        if kw.get("lr_scheduler") is not None:
            print(f"start at step {state.global_step}: lr {kw['lr_scheduler'].get_last_lr()[0]:.3g}, "
                  f"mask rate {self.collator.mlm.mlm_probability if self.collator else '?'}", flush=True)

    def on_step_end(self, targs, state, control, **kw):
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        self.local_steps += 1                             # steps in this process; global_step starts high on resume
        self.set_mask_rate(state.global_step)
        if self.stable_steps and state.global_step == self.stable_steps:
            control.should_save = True                    # full trainer state at the branch point (see on_save)
        if self.local_steps == 20:                        # skip compile/warm-up steps in the rate
            self.warm_t, self.warm_step = now, state.global_step
        seen = state.global_step * self.tps
        while self.save_at and seen >= self.save_at[0]:
            mark = self.save_at.pop(0)
            d = self.out / f"tok-{mark // 1_000_000}M"
            if d.exists():                                # saved by an earlier job of this run; don't overwrite
                continue
            tmp = d.with_name(d.name + ".tmp")            # write, then rename: a kill mid-save never leaves a
            shutil.rmtree(tmp, ignore_errors=True)        # half-written tok-* that later chunks would skip
            kw["model"].save_pretrained(tmp)
            self.tok.save_pretrained(tmp)
            os.replace(tmp, d)
            print(f"saved {d} at step {state.global_step}", flush=True)
        if self.args.stop_after_minutes and now - START > self.args.stop_after_minutes * 60:
            print(f"time's up at step {state.global_step}: saving a resumable checkpoint and stopping", flush=True)
            control.should_save = True
            control.should_training_stop = True
        if control.should_save:                           # the Trainer saves checkpoint-<step> right after this;
            out = Path(targs.output_dir)                  # record the corpus position first, so it can't be missing
            out.mkdir(parents=True, exist_ok=True)
            (out / f"data_state-{state.global_step}.json").write_text(json.dumps(
                {"step": state.global_step, "lines": self.progress.get("lines", 0), "tokens": self.args.tokens,
                 "recipe": recipe(self.args)}), encoding="utf-8")
        if state.global_step % 50 == 0 and self.warm_t and state.global_step > self.warm_step:
            rate = (state.global_step - self.warm_step) * self.tps / (now - self.warm_t)
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            self.result = {"step": state.global_step, "tokens_seen": seen, "tokens_per_s": rate,
                           "elapsed_min": (now - self.t0) / 60, "peak_gpu_gb": mem}
            print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in self.result.items()}), flush=True)
        if self.args.benchmark_minutes and now - self.t0 > self.args.benchmark_minutes * 60:
            control.should_training_stop = True

    def on_save(self, targs, state, control, **kw):
        print(f"resumable checkpoint at step {state.global_step}, corpus line {self.progress.get('lines', 0):,}",
              flush=True)
        if self.stable_steps and state.global_step == self.stable_steps:
            # keep the branch point: save_total_limit would delete checkpoint-<step> at the next save
            branch = self.out / f"stable-{tok_label(self.args.stable_tokens)}"
            if not branch.exists():
                tmp = branch.with_name(branch.name + ".tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(Path(targs.output_dir) / f"checkpoint-{state.global_step}", tmp)
                shutil.copy(Path(targs.output_dir) / f"data_state-{state.global_step}.json", tmp / "data_state.json")
                os.replace(tmp, branch)
                print(f"branch point kept: {branch}", flush=True)
            write_eval(self.out, f"stable-{tok_label(self.args.stable_tokens)}",
                       heldout_loss(kw["model"], self.tok, self.args, self.out.parent), state.global_step)


def tok_label(n):
    return f"{n // 1_000_000}M" if n >= 1_000_000 else f"{n // 1000}k"


def recipe(args):
    """Settings that must match for a run to continue another run's trainer state (the schedule length may differ)."""
    return {k: getattr(args, k) for k in ("model", "lr", "warmup_tokens", "mlm_prob", "batch", "seq_len",
                                           "doc_mask", "schedule", "seed")}


def write_eval(root, name, res, step):
    root.mkdir(parents=True, exist_ok=True)
    f = root / "eval.json"
    data =json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    data[name] = {**res, "step": step}
    f.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"held-out MLM loss [{name}]: {res['heldout_mlm_loss']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--model", default="jhu-clsp/mmBERT-base")
    ap.add_argument("--tokens", type=parse_tokens, default=parse_tokens("500M"), help="training budget, e.g. 200M")
    ap.add_argument("--save-at", type=lambda s: [parse_tokens(x) for x in s.split(",")], default=[])
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64, help="sequences per optimizer step (HingBERT: 64)")
    ap.add_argument("--micro-batch", type=int, help="sequences per forward pass; default 16 on >=40 GB GPUs, "
                    "8 on smaller ones (V100 32 GB). 32 OOMed on an A40 before the sparse-head fix")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="auto: bf16 on Ampere+ (A40/L40S/A100), fp16 with loss scaling on V100")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=544)
    ap.add_argument("--run", default="hingmmbert")
    ap.add_argument("--benchmark-minutes", type=float, help="stop after this long and print projections")
    ap.add_argument("--stop-after-minutes", type=float,
                    help="save a resumable checkpoint and exit after this long; rerun the same command to continue")
    ap.add_argument("--checkpoint-every", type=int, default=500,
                    help="optimizer steps between resumable checkpoints (~4 GB each, only the latest is kept)")
    ap.add_argument("--schedule", choices=["linear", "wsd"], default="linear",
                    help="linear: 6%% warmup + linear decay over --tokens (the original pilot); wsd: see above")
    ap.add_argument("--warmup-tokens", type=parse_tokens, default=parse_tokens("20M"))
    ap.add_argument("--stable-tokens", type=parse_tokens, help="wsd: end of the constant-LR phase (branch point)")
    ap.add_argument("--decay-tokens", type=parse_tokens, default=parse_tokens("20M"))
    ap.add_argument("--decay-mlm-prob", type=float, help="mask rate during the decay (default: --mlm-prob)")
    ap.add_argument("--doc-mask", action="store_true", help="per-tweet attention + positions (ModernBERT only)")
    ap.add_argument("--init-from", type=Path, help="wsd: continue from another run's stable-<N>M branch point")
    ap.add_argument("--eval-lines", type=int, default=20000, help="validation lines for the held-out MLM loss")
    ap.add_argument("--eval-only", help="score this model dir on the held-out MLM loss and exit")
    args = ap.parse_args()
    if args.decay_mlm_prob is None:
        args.decay_mlm_prob = args.mlm_prob
    if args.schedule == "wsd":
        if not args.stable_tokens:
            ap.error("--schedule wsd needs --stable-tokens")
        args.tokens = args.stable_tokens + args.decay_tokens
    set_seed(args.seed)
    cuda = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability() if cuda else (0, 0)
    # is_bf16_supported() can say yes on a V100 via slow emulation, so decide by compute capability
    prec = args.precision if args.precision != "auto" else ("bf16" if cap[0] >= 8 else "fp16" if cuda else "fp32")
    if args.micro_batch is None:
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else 0
        args.micro_batch = 16 if mem_gb >= 38 else 8          # an A100 "40 GB" reports 39.4 GiB
    print(f"gpu: {torch.cuda.get_device_name() if cuda else 'none'}, precision {prec}, micro-batch {args.micro_batch}",
          flush=True)

    src = str(args.eval_only or args.model)
    tok = AutoTokenizer.from_pretrained(src)
    # Score only the masked tokens: with mmBERT's 256k vocab, full logits for 32x512 tokens are ~16 GB.
    # ModernBERT reads this flag once at construction (setting model.config afterwards does nothing;
    # that OOM'd job 12919395), so it has to go in as a from_pretrained override.
    is_modernbert = "modernbert" in AutoConfig.from_pretrained(src).model_type
    if args.doc_mask and not is_modernbert:
        raise SystemExit("--doc-mask builds ModernBERT's per-layer-type mask dict; not supported for this model")
    extra = {"sparse_prediction": True} if is_modernbert else {}
    model = AutoModelForMaskedLM.from_pretrained(src, dtype=torch.float32, **extra)
    print(f"sparse MLM head: {getattr(model, 'sparse_prediction', 'n/a')}", flush=True)
    root = Path(os.environ.get("KEEP_DIR", HERE / "results" / "pretrain")) / args.run

    if args.eval_only:
        model.to("cuda" if cuda else "cpu")
        res = heldout_loss(model, tok, args, root.parent)
        write_eval(root, str(args.eval_only), res, 0)
        return

    accum = max(1, args.batch // args.micro_batch)
    tokens_per_step = args.micro_batch * accum * args.seq_len
    steps = math.ceil(args.tokens / tokens_per_step)
    stable_steps = math.ceil(args.stable_tokens / tokens_per_step) if args.schedule == "wsd" else None
    ckpt_dir = os.environ.get("CKPT_ROOT") or str(root / "trainer")

    # Resume: the Trainer restores weights, optimizer, LR schedule, RNG and step from the latest
    # checkpoint-<step>; the corpus position comes from data_state-<step>.json, written just before
    # that checkpoint (the Trainer's own data skipping would re-tokenize everything already seen).
    # --init-from does the same from another run's kept branch point (stable-<N>M).
    last = None if args.benchmark_minutes or not os.path.isdir(ckpt_dir) else get_last_checkpoint(ckpt_dir)
    state_file = None
    if last:
        state_file = Path(ckpt_dir) / f"data_state-{int(Path(last).name.split('-')[-1])}.json"
    elif args.init_from:
        if args.schedule != "wsd":
            raise SystemExit("--init-from needs --schedule wsd")
        last, state_file = str(args.init_from), args.init_from / "data_state.json"
    skip = 0
    if last:
        if not state_file.exists():
            raise SystemExit(f"{state_file} missing, so the corpus position for {last} is unknown")
        st = json.loads(state_file.read_text(encoding="utf-8"))
        if args.schedule == "wsd":                        # the LR at any step depends only on the recipe, so a
            if st.get("recipe") != recipe(args):          # longer run may continue a shorter one's stable phase
                raise SystemExit(f"{last} was trained with {st.get('recipe')}, this run is {recipe(args)}")
            if st["step"] > stable_steps:
                raise SystemExit(f"{last} is past this run's stable phase ({st['step']} > {stable_steps} steps)")
        elif st["tokens"] != args.tokens:
            raise SystemExit(f"{last} belongs to a {st['tokens']:,}-token run, this is {args.tokens:,}: "
                             "the LR schedule would not match. Use another --run or CKPT_ROOT.")
        skip = st["lines"]
        print(f"resuming from {last} (step {st['step']}), skipping {skip:,} corpus lines", flush=True)

    progress = {"lines": skip}
    train = PackedCorpus(args.corpus, "concatenated_train_final_shuffled.txt", tok, args.seq_len,
                         skip_lines=skip, progress=progress, doc_ids=args.doc_mask)
    print(f"{args.model}: {steps} steps x {tokens_per_step} tokens = {steps * tokens_per_step / 1e6:.0f}M tokens",
          flush=True)

    targs = TrainingArguments(
        output_dir=ckpt_dir, max_steps=steps,
        per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=accum,
        learning_rate=args.lr, warmup_steps=0.06, lr_scheduler_type="linear", weight_decay=0.01,
        bf16=prec == "bf16", fp16=prec == "fp16", logging_steps=50, report_to="none", seed=args.seed,
        save_strategy="no" if args.benchmark_minutes else "steps", save_steps=args.checkpoint_every,
        save_total_limit=1, ignore_data_skip=True,        # PackedCorpus skips by itself (above)
        dataloader_num_workers=0,                         # one streaming reader; tokenization keeps up
    )
    collator = DocMaskCollator(tok, args.mlm_prob, getattr(model.config, "sliding_window", None))
    meter = Meter(tokens_per_step, args, root, tok, progress, collator, stable_steps)
    # decay starts exactly at the branch step (stable_steps), not mid-step at an unrounded token count
    wsd = (dict(tps=tokens_per_step, warmup=args.warmup_tokens, stable=stable_steps * tokens_per_step,
                decay=args.decay_tokens) if args.schedule == "wsd" else None)
    trainer = WSDTrainer(model=model, args=targs, train_dataset=train, callbacks=[meter], data_collator=collator,
                         wsd=wsd)
    trainer.train(resume_from_checkpoint=last)

    if args.benchmark_minutes:
        r = meter.result
        if not r:
            raise SystemExit("too few steps to measure; run longer")
        print(f"\n== benchmark: {r['tokens_per_s']:,.0f} tokens/s, peak GPU {r['peak_gpu_gb']:.1f} GB")
        print(f"{'budget':>8} {'hours':>7} {'SU @' + str(SU_PER_MIN) + '/min':>12}")
        for b in ("100M", "200M", "500M", "1.2B", "2.4B"):
            h = parse_tokens(b) / r["tokens_per_s"] / 3600
            print(f"{b:>8} {h:7.1f} {h * 60 * SU_PER_MIN:12,.0f}")
        return

    if meter.local_steps == 0:                            # e.g. resumed past the end of the corpus: a chunk that
        raise SystemExit("no training steps ran; not continuing")  # exits 0 here would resubmit itself forever
    if trainer.state.global_step < steps:
        print(f"stopped at step {trainer.state.global_step}/{steps}; rerun the same command to continue", flush=True)
        return

    final = root / f"tok-{tok_label(args.tokens)}"
    if not final.exists():
        trainer.save_model(str(final))
        tok.save_pretrained(final)
    if args.schedule == "wsd":
        write_eval(root, final.name, heldout_loss(trainer.model, tok, args, root.parent), trainer.state.global_step)
    (root / "run.json").write_text(json.dumps({**vars(args), "corpus": str(args.corpus), "steps": steps,
                                               "tokens_per_step": tokens_per_step,
                                               "last": meter.result}, indent=2, default=str), encoding="utf-8")
    (root / "DONE").touch()                               # tells pretrain_pilot.sbatch not to queue another chunk
    print(f"done; checkpoints under {root}")


if __name__ == "__main__":
    main()

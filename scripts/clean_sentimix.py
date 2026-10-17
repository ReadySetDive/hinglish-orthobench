"""Clean SentiMix: data/raw/*conll*.txt + test_labels -> data/clean/sentimix/{train,dev,test}.jsonl.

  python scripts/clean_sentimix.py

Raw files (data/raw/): train_14k_split_conll.txt, dev_3k_split_conll.txt,
Hindi_test_unalbelled_conll_updated.txt, test_labels_hinglish.txt. Research use only: Matt shares them
in Discord; never re-upload. CoNLL style: token and tag (Hin/Eng/O) per line, meta lines carry id and label.

Contract (owner: Shail):
- Read only from data/raw. Write only to data/clean/sentimix/. Never edit outputs by hand.
- Parse the CoNLL files into train.jsonl, dev.jsonl, test.jsonl, one JSON object per line matching
  data.loaders.Example exactly: {"id": str, "label": "negative"|"neutral"|"positive",
  "toks": [str], "tags": ["Hin"|"Eng"|"O"]}, toks and tags the same length. Join test with its
  labels file. Validate every row by constructing Example(**row) before writing it.
- Keep every tweet: no dedup, no relabeling here (the modelling side decides that). Document any
  token or tag repairs you make, here and in provenance.json.
- provenance.json: {inputs: {file: sha256}, rows_in, rows_out, dropped: {reason: count},
  rules: [...], git_commit}.
- Deterministic: same input, same output, byte for byte.
"""

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
OUT = REPO / "data" / "clean" / "sentimix"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def write_provenance(inputs: list[Path], rows_in: int, rows_out: int, dropped: dict, rules: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = {"inputs": {p.name: sha256(p) for p in inputs}, "rows_in": rows_in, "rows_out": rows_out,
            "dropped": dropped, "rules": rules, "git_commit": git_commit()}
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()

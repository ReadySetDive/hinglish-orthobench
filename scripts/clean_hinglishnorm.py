"""Clean hinglishNorm: data/raw/hinglishNorm*.json -> data/clean/hinglishnorm/.

  python scripts/clean_hinglishnorm.py

Raw files (data/raw/): hinglishNorm.json, hinglishNorm_trainSet.json, hinglishNorm_testSet.json from
https://github.com/piyushmakhija5/hinglishNorm (dataset/), CC BY-NC-SA 4.0. Rows: {id, inputText, tags,
normalizedText}; tags is a stringified list, one per input token, off by one in ~15% of rows.

Contract (owner: Shail):
- Read only from data/raw. Write only to data/clean/hinglishnorm/. Never edit outputs by hand.
- Decide and document, here and in provenance.json: how misaligned `tags` rows are handled, how
  duplicate and gibberish rows are detected, what is dropped vs repaired.
- Output: pairs.jsonl with aligned (raw_token, normalized_token, tag) rows, or sentence pairs,
  whichever the variant functions need (agree with Samruddhi and Medini), plus provenance.json:
  {inputs: {file: sha256}, rows_in, rows_out, dropped: {reason: count}, rules: [...], git_commit}.
- Deterministic: same input, same output, byte for byte.
"""

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
OUT = REPO / "data" / "clean" / "hinglishnorm"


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

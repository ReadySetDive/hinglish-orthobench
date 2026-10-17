"""The published datasets, read straight with the minimum corrections. @matt.
Downloads into data/raw/ on first use (SentiMix from the Hugging Face re-upload of the original CoNLL files,
hinglishNorm from its GitHub repo, CC BY-NC-SA 4.0; about 11 MB total). The fallback data/__init__.py uses
until data.loaders is implemented; also importable from data.loaders as a starting point."""

import ast
import json
import urllib.request
from pathlib import Path
from typing import cast

from data.schema import Label, Row, Tweet

RAW = Path(__file__).resolve().parent / "raw"
_SM = {"train": "train_14k_split_conll.txt", "dev": "dev_3k_split_conll.txt", "test": "Hindi_test_unalbelled_conll_updated.txt"}
_HN = {"all": "hinglishNorm.json", "train": "hinglishNorm_trainSet.json", "test": "hinglishNorm_testSet.json"}
_URL = {"sentimix": "https://huggingface.co/datasets/RTT1/SentiMix/resolve/main/",
        "hinglishnorm": "https://raw.githubusercontent.com/piyushmakhija5/hinglishNorm/master/dataset/"}


def _file(dataset: str, name: str) -> Path:
    """data/raw/<dataset>/<name>, downloading it if it is not there yet."""
    path = RAW / dataset / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URL[dataset] + name, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def load_sentimix_raw(split: str) -> list[Tweet]:
    path = _file("sentimix", _SM[split])
    tweets: list[Tweet] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if p[0] == "meta" and len(p) >= 2:
            tweets.append(cast(Tweet, {"id": p[1], "label": p[2] if len(p) > 2 else None, "toks": [], "tags": []}))
        elif len(p) == 2 and tweets:
            tweets[-1]["toks"].append(p[0])
            tweets[-1]["tags"].append(p[1])
    if split == "test":
        lines = _file("sentimix", "test_labels_hinglish.txt").read_text(encoding="utf-8").splitlines()[1:]
        labels = dict(cast(tuple[str, Label], tuple(l.strip().split(","))) for l in lines if l.strip())
        for t in tweets:
            t["label"] = labels[t["id"]]
            t["toks"] = [_unmojibake(tok) for tok in t["toks"]]
    return tweets


def load_hinglishnorm_raw(split: str = "all") -> list[Row]:
    path = _file("hinglishnorm", _HN[split])
    rows = json.loads(path.read_text(encoding="utf-8"))
    for r in rows:
        if isinstance(r["tags"], str):
            r["tags"] = ast.literal_eval(r["tags"])
    return rows


def _unmojibake(tok: str) -> str:
    """Undo UTF-8 text that was decoded as cp1252 ("â€¦" -> "…"); unchanged if it does not round-trip."""
    if not any("\u0080" <= c <= "ÿ" for c in tok):
        return tok
    try:
        return bytes(ord(c) if ord(c) < 256 and c.encode("cp1252", "ignore") == b"" else c.encode("cp1252")[0] for c in tok).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError, IndexError):
        return tok

if __name__ == '__main__':
    for row in load_hinglishnorm_raw():
        print(row)
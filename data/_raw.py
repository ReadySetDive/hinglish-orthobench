"""The published datasets, read straight with the minimum corrections. @matt.
Downloads into data/raw/ on first use (SentiMix from the Hugging Face re-upload of the original CoNLL files,
hinglishNorm from its GitHub repo, about 11 MB; HingCorpus from the team's Hub mirror, 2.5 GB, and Dakshina's Hindi
lexicons from Google's release, only pulled when something asks for them; the SM80 rafts from the team's public
dataset, 0.3 MB). The raw loaders that data.loaders builds on."""

import ast
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterator, Literal, cast

from data.schema import Label, Row, Tweet

RAW = Path(__file__).resolve().parent / "raw"
_SM = {"train": "train_14k_split_conll.txt", "dev": "dev_3k_split_conll.txt", "test": "Hindi_test_unalbelled_conll_updated.txt"}
_HN = {"all": "hinglishNorm.json", "train": "hinglishNorm_trainSet.json", "test": "hinglishNorm_testSet.json"}
_HC = {"train": "R11_final_data/concatenated_train_final_shuffled.txt", "validation": "R11_final_data/concatenated_validation.txt"}
_DK = "dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.{}.tsv"
_URL = {"sentimix": "https://huggingface.co/datasets/RTT1/SentiMix/resolve/main/",
        "hinglishnorm": "https://raw.githubusercontent.com/piyushmakhija5/hinglishNorm/master/dataset/",
        "hingcorpus": "https://huggingface.co/datasets/hinglish-orthobench/HingCorpus/resolve/main/",
        "sm80": "https://huggingface.co/datasets/hinglish-orthobench/sm80-rafts/resolve/main/",
        "dakshina": "https://storage.googleapis.com/gresearch/dakshina/"}


def _file(dataset: str, name: str) -> Path:
    """data/raw/<dataset>/<name>, downloading it if it is not there yet."""
    path = RAW / dataset / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URL[dataset] + name, timeout=60) as r, path.open("wb") as f:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                f.write(chunk)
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


def load_dakshina_lexicon() -> list[tuple[str, str, int]]:
    """Dakshina's Hindi lexicon, all splits: (Devanagari word, romanization, annotators). Pulled from the 2 GB tarball
    on first use; only the lexicons are kept."""
    splits = ("train", "dev", "test")
    paths = [RAW / "dakshina" / _DK.format(split).rsplit("/", 1)[1] for split in splits]
    if not all(path.exists() for path in paths):
        tarball = _file("dakshina", "dakshina_dataset_v1.0.tar")
        with tarfile.open(tarball) as tar:
            for split, path in zip(splits, paths):
                lexicon = tar.extractfile(_DK.format(split))
                assert lexicon
                path.write_bytes(lexicon.read())
        tarball.unlink()
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            devanagari, roman, annotators = line.split("\t")
            rows.append((devanagari, roman, int(annotators)))
    return rows


def hingcorpus_path() -> Path:
    """The L3Cube-HingCorpus (roman) tarball, 2.5 GB, CC BY-NC-SA 4.0. Never extracted: read it with load_hingcorpus."""
    return _file("hingcorpus", "L3Cube-HingCorpus_roman.tar.gz")


def sm80_rafts_path() -> Path:
    """data/raw/sm80/rafts.json: the 3,155 SM80 rafts, each a Devanagari word and its spellings' counts."""
    return _file("sm80", "rafts.json")


def load_hingcorpus(split: Literal["train", "validation"] = "train") -> Iterator[str]:
    """One Hinglish tweet per line, streamed straight out of the tarball: 52.9M lines of train, about 5.5M of validation.
    Tweets are roman script with @mentions already removed; some lines are symbols only."""
    with tarfile.open(hingcorpus_path(), "r:*") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(_HC[split]):
                raw = tar.extractfile(m)
                assert raw
                for line in raw:
                    yield line.decode("utf-8", errors="replace").rstrip("\n")
                return
    raise FileNotFoundError(f"{_HC[split]} not in {hingcorpus_path()}")


def _unmojibake(tok: str) -> str:
    """Undo UTF-8 text that was decoded as cp1252 ("â€¦" -> "…"); unchanged if it does not round-trip."""
    if not any("\u0080" <= c <= "ÿ" for c in tok):
        return tok
    try:
        return bytes(ord(c) if ord(c) < 256 and c.encode("cp1252", "ignore") == b"" else c.encode("cp1252")[0] for c in tok).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError, IndexError):
        return tok


if __name__ == "__main__":
    print(len(load_sentimix_raw("dev")), "dev tweets;", len(load_hinglishnorm_raw()), "hinglishNorm rows")
    if hingcorpus_path().exists():
        for i, line in zip(range(3), load_hingcorpus("validation")):
            print(ascii(line))

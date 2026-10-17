"""Download both datasets as published into data/raw/. @matt.

  python -m data.download

Skips files already present. SentiMix comes from the Hugging Face re-upload of the original CoNLL files;
hinglishNorm from its GitHub repo (CC BY-NC-SA 4.0).
"""

import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
SOURCES = {
    "sentimix": ("https://huggingface.co/datasets/RTT1/SentiMix/resolve/main/", [
        "train_14k_split_conll.txt", "dev_3k_split_conll.txt",
        "Hindi_test_unalbelled_conll_updated.txt", "test_labels_hinglish.txt"]),
    "hinglishnorm": ("https://raw.githubusercontent.com/piyushmakhija5/hinglishNorm/master/dataset/", [
        "hinglishNorm.json", "hinglishNorm_trainSet.json", "hinglishNorm_testSet.json"]),
}

if __name__ == "__main__":
    for name, (base, files) in SOURCES.items():
        (RAW / name).mkdir(parents=True, exist_ok=True)
        for f in files:
            dest = RAW / name / f
            if not dest.exists():
                with urllib.request.urlopen(base + f, timeout=60) as r:
                    dest.write_bytes(r.read())
            print(f"{dest.relative_to(RAW.parent.parent)}  {dest.stat().st_size:,} bytes")

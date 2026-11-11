"""Counts the rafts are built from: hinglishNorm changes and tags, Dakshina romanizations, SentiMix tags. @matt."""

import string
from collections import Counter, defaultdict

from data import load_hinglishnorm, load_sentimix
from data._raw import load_dakshina_lexicon


def evidence() -> dict:
    # Words are paired by position, so only sentences whose three sequences line up.
    sentences = [sentence for sentence in load_hinglishnorm()
                 if len(sentence["inputText"].split()) == len(sentence["normalizedText"].split()) == len(sentence["tags"])]
    written, normalized, kept, changes = Counter(), Counter(), Counter(), Counter()
    tags = defaultdict(Counter)
    for sentence in sentences:
        for written_word, normalized_word, tag in zip(sentence["inputText"].lower().split(),
                                                      sentence["normalizedText"].lower().split(), sentence["tags"]):
            tags[written_word][tag] += 1
            if tag != "Hindi":
                continue
            written[written_word] += 1
            normalized[normalized_word] += 1
            if written_word == normalized_word:
                kept[written_word] += 1
            else:
                changes[written_word, normalized_word] += 1

    dakshina = defaultdict(Counter)
    for devanagari, roman, annotators in load_dakshina_lexicon():
        dakshina[devanagari][roman.lower()] += annotators

    sentimix = defaultdict(lambda: [0, 0])
    for split in ("train", "dev", "test"):
        for tweet in load_sentimix(split):
            for token, tag in zip(tweet["toks"], tweet["tags"]):
                word = token.lower().strip(string.punctuation)
                if word and tag in ("Hin", "Eng"):
                    sentimix[word][tag == "Eng"] += 1

    return {
        "hinglishnorm": {"written": written, "normalized": normalized, "kept": kept,
                         "changes": [[w, n, count] for (w, n), count in changes.items()]},
        "hinglishnorm_tags": {word: [counts["Looks Good"], counts["Hindi"]] for word, counts in tags.items()
                              if counts["Looks Good"] or counts["Hindi"]},
        "dakshina": dakshina,
        "sentimix": sentimix,
    }


if __name__ == "__main__":
    sources = evidence()
    print(f"hinglishNorm: {len(sources['hinglishnorm']['changes'])} distinct changes; "
          f"Dakshina: {len(sources['dakshina'])} words; SentiMix: {len(sources['sentimix'])} words")

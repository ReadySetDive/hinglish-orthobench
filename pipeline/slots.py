"""The SM80 rafts, the slots of a tweet, and the text of a tweet with words respelled. Used by the other steps; not run
on its own.

A raft is one Hindi word with the spellings (Roman letters) of it in SentiMix that pass the SM80 rule
(data/raw/sm80/rafts.json, 3,155 rafts, downloaded on first use).
A slot is a Hin-tagged token whose word, lowercased and stripped of the punctuation around it, is a spelling in a raft;
not part of a mention, hashtag or contraction: not after @, #, _ or an apostrophe, nor after a token ending in @ or #
(".#"), nor before an apostrophe and a contraction ending, which text() joins into one word ("that ’ s").
Every encoder reads a tweet as text(): its tokens rejoined as the tweet was written (the TF-IDF baselines read the tokens
joined by spaces, pipeline.tfidf). The encoders read at most MAX_LEN pieces.
"""

import json
import re
import string

from data._raw import sm80_rafts_path

MAX_LEN = 128   # fine-tuning and scoring must cut a tweet at the same length

raft_mates = {}     # spelling -> the other spellings of its raft
for raft in json.load(open(sm80_rafts_path(), encoding="utf-8")):
    for spelling in raft["spellings"]:
        assert spelling not in raft_mates, spelling
        raft_mates[spelling] = [other for other in raft["spellings"] if other != spelling]


def word_of(token):
    return token.lower().strip(string.punctuation)


def slots(tweet):
    toks = tweet["toks"]
    return [position for position, (token, tag) in enumerate(zip(toks, tweet["tags"]))
            if tag == "Hin" and word_of(token) in raft_mates
            and not (position and (toks[position - 1] in ("@", "#", "_", "'", "’") or toks[position - 1].endswith(("@", "#"))))
            and not (toks[position + 1:position + 2] in (["'"], ["’"])
                     and toks[position + 2:position + 3] in (["t"], ["s"], ["re"], ["ve"], ["ll"], ["d"], ["m"]))]


def text(toks):
    """The tokens rejoined: URLs, mentions, hashtags and contractions put back together, no space before closing punctuation."""
    joined = " ".join(toks)
    joined = re.sub(r"(https?)\s*//\s*t\s*\.?\s*co\s*/\s*(\S+)", r"\1://t.co/\2", joined)
    joined = re.sub(r"(https?)\s*//\s*", r"\1://", joined)
    joined = re.sub(r"([@#])\s+(\w+(?:\s+_\s+\w+|\s+_(?=\s|$))*)",
                    lambda match: match.group(1) + re.sub(r"\s+", "", match.group(2)),
                    joined)
    joined = re.sub(r"(\w)\s+([’'])\s+(t|s|re|ve|ll|d|m)\b", r"\1\2\3", joined)
    joined = re.sub(r"\s+([.,!?;:…)\]%])", r"\1", joined)
    joined = re.sub(r"([(\[])\s+", r"\1", joined)
    return joined.strip()


def respelled(token, spelling):
    """The token with its word replaced by the spelling, capitalization and the punctuation around the word kept.
    A mixed-case word (nHi) comes back lowercase: only all capitals and a capital first letter are kept."""
    word = token.strip(string.punctuation)
    # a one-letter capital is a capitalized word, not shouting
    if word[:1].isupper():
        spelling = spelling.upper() if word.isupper() and len(word) > 1 else spelling.capitalize()
    return token.replace(word, spelling, 1)


def respelled_text(toks, spellings):
    """The tweet's text with the word at each position replaced by its new spelling ({position: spelling}).
    The text is built around a stand-in for each word and the spellings dropped in after, so a new spelling cannot
    change how the tokens around it are rejoined."""
    stand_ins = {position: f"SWAPPED{position}WORDQZX" for position in spellings}
    template = text([respelled(token, stand_ins[position]) if position in spellings else token
                     for position, token in enumerate(toks)])
    for position, spelling in spellings.items():
        word = toks[position].strip(string.punctuation)
        template = template.replace(respelled(word, stand_ins[position]), respelled(word, spelling), 1)
    return template

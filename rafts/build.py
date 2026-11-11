"""python -m rafts.build -> results/rafts/rafts.json: [{"devanagari": [...], "spellings": {spelling: share}}]. @matt.
Rules and their reasons: rafts/rules.md."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from rafts.evidence import evidence

OUT = Path(__file__).resolve().parents[1] / "results" / "rafts" / "rafts.json"
MIN_CHANGES = 4


def is_devanagari(spelling):
    return any("ऀ" <= character <= "ॿ" for character in spelling)


def build(sources) -> list[dict]:
    # 1.
    hinglishnorm = sources["hinglishnorm"]
    entries = [(w, n) for w, n, count in hinglishnorm["changes"]
               if count >= MIN_CHANGES and count / hinglishnorm["written"][w] > 0.5]
    hinglishnorm_spellings = {spelling for entry in entries for spelling in entry}
    weight = Counter({spelling: hinglishnorm["written"].get(spelling, 0) + hinglishnorm["normalized"].get(spelling, 0)
                      - hinglishnorm["kept"].get(spelling, 0) for spelling in hinglishnorm_spellings})

    # 2 and 3.
    annotations_by_roman = Counter()
    for romans in sources["dakshina"].values():
        annotations_by_roman.update(romans)
    links = list(entries)
    for devanagari, romans in sources["dakshina"].items():
        for roman, annotators in romans.items():
            if annotators / annotations_by_roman[roman] > 0.5 and roman not in hinglishnorm_spellings:
                links.append((roman, devanagari))
                weight[roman] += annotators

    parent = {}

    def root(spelling):
        parent.setdefault(spelling, spelling)
        while parent[spelling] != spelling:
            parent[spelling] = parent[parent[spelling]]
            spelling = parent[spelling]
        return spelling

    for a, b in links:
        parent[root(a)] = root(b)
    linked_sets = defaultdict(list)
    for spelling in list(parent):
        linked_sets[root(spelling)].append(spelling)

    # 4 and 5.
    english = {word for word, (looks_good, hindi) in sources["hinglishnorm_tags"].items() if looks_good > hindi}
    rafts = []
    for linked in linked_sets.values():
        spellings = sorted((s for s in linked if not is_devanagari(s) and s not in english), key=lambda s: (-weight[s], s))
        if len(spellings) < 2:
            continue
        total = sum(weight[s] for s in spellings)
        rafts.append({"devanagari": sorted(s for s in linked if is_devanagari(s)),
                      "spellings": {s: round(weight[s] / total, 4) for s in spellings}})
    rafts.sort(key=lambda raft: -len(raft["spellings"]))
    return rafts


if __name__ == "__main__":
    rafts = build(evidence())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rafts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rafts)} rafts, {sum(len(raft['spellings']) for raft in rafts)} spellings -> {OUT}")

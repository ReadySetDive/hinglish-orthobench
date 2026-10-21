"""normalization_natural_lang. @samruddhi. Contract: variants/README.md.

Human-attested Hindi spelling normalization derived from hinglishNorm.

The public function follows the shared contract in ``variants/README.md``.  The
expensive work is done once, when this module is imported: sentence pairs are
aligned, trustworthy Hindi one-token substitutions are counted, conflicts are
filtered, and mapping chains are collapsed.  Calls to
``normalization_natural_lang`` are therefore constant-time dictionary lookups.
"""

from __future__ import annotations

import string
from collections import Counter, defaultdict
from typing import Iterable, Sequence

from data import load_hinglishnorm
from data.schema import Row


# The shared loader downloads the small corpus on first use and returns cleaned Row objects once data/loaders.py is implemented.  
# The contract asks each natural-language variant module to call it exactly once at module level.
ROWS = load_hinglishnorm()
# loader contains hinglishnorm rows
# output: a collection of row dictionaries

# config constants 
_EDGE_PUNCTUATION = string.punctuation + "“”‘’…" # what to remove from start and end
_HINDI_TAG = "hindi" # The tag required before a spelling pair is accepted
_GAP_COST = 1.0 # Cost of inserting or deleting a word during alignment
_MAX_PAIR_DISTANCE = 0.75 #maximum permitted spelling difference
_MIN_WINNER_SHARE = 0.60 # minimum fraction of votes required for a spelling to be accepted

######### cleaning #########
def _clean_token(token: str) -> str:
    # convert to lowercase
    # removes trailing punctuation, but keeps internal punctuaation unchanged (Eg "a,b" --> a,b)
    return token.casefold().strip(_EDGE_PUNCTUATION)


######### Normalzied edit distance #########
# edit_distance: how many operations need to be performed to convert the word left to word right
# allowed ops: add char, delete char, substitue char
def _edit_distance(left: str, right: str) -> int:
    """Return character Levenshtein distance using two dynamic-programming rows."""
    # left should always be the longer string
    if len(left) < len(right):
        left, right = right, left

    # Dynamic programming approach
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]

        for right_index, right_char in enumerate(right, start=1):
            # is there a mismatch?
            mismatch = (left_char != right_char)
                # 0 if the chars are same, 1 otheriwse

            # possible operations
            insertion_cost = current[-1] + 1
            deletion_cost = previous[right_index] + 1
            substitution_cost = previous[right_index - 1] + mismatch

            # choose operation is the cheapest
            cheapest_op = min(insertion_cost, deletion_cost, substitution_cost)
            current.append(cheapest_op)

        #update current    
        previous = current
    return previous[-1]

# normalized distance = edit distance / len of bigger word
def _normalized_distance(left: str, right: str) -> float:
    return _edit_distance(left, right) / max(len(left), len(right), 1)



######### Alignment #########
# how reasonable is it to substitute one word for another?
# eg: its reasonable to substitute "achha" for "acha" (edit distance = 1, normalized distance = 0.2)
# not reasonable to substitute "achha" for "bahut" (edit distance = 5, normalized distance = 1.0)
# thus, words with high substituion cost are probably not spelling variants of each other
def _substitution_cost(left: str, right: str) -> float:
    # cost 0 for same words
    if left == right:
        return 0.0

    # for different words, cost depends on normalised distance value
    return 0.5 + 2.0 * _normalized_distance(left, right)


# input :
    # source: original noisy sentence
    # target: normalized sentence
# goal: pair words in the original sentence with their counterparts in the normalized sentence
# output: list of (src word index, corresponding target word index)
    # "None" instead of index in case of insertion or deletion
def _align_tokens(source: Sequence[str], target: Sequence[str]) -> list[tuple[int | None, int | None]]:
    source_size = len(source)
    target_size = len(target)

    # 1. create the table for dynamic programming
    # cost[i][j] = cheapest cost of aligning source[0:i] with target[0:j]
    costs = [[0.0] * (target_size + 1) for _ in range
    (source_size + 1)]
    # back[i][j] = action that led to the cheapest cost of aligning source[0:i] with target[0:j]
        # actions: "pair" (substitute), "delete", "insert"
    back: list[list[str | None]] = [[None] * (target_size + 1) for _ in range(source_size + 1)]

    # 2. initialize edges
    for source_index in range(1, source_size + 1):
        costs[source_index][0] = source_index * _GAP_COST
        back[source_index][0] = "delete"
    for target_index in range(1, target_size + 1):
        costs[0][target_index] = target_index * _GAP_COST
        back[0][target_index] = "insert"

    # 3. fill in the table
    # for every (src word, target word) pair, compare the three actions (substitute, delete, insert) and choose the cheapest one
    for source_index in range(1, source_size + 1):
        for target_index in range(1, target_size + 1):
            # costs for each action
            pair_cost = costs[source_index - 1][target_index - 1] + _substitution_cost(source[source_index - 1], target[target_index - 1])

            delete_cost = costs[source_index - 1][target_index] + _GAP_COST
            insert_cost = costs[source_index][target_index - 1] + _GAP_COST

            # candidate actions
            candidates = (
                (pair_cost, "pair"),
                (delete_cost, "delete"),
                (insert_cost, "insert")
            )

            # choose cheapest
            # tie breaker: pair (substitution) > deletion > insertion
            best_cost, best_action = min(candidates, key=lambda item: (item[0], item[1] != "pair"))

            # update table
            costs[source_index][target_index] = best_cost
            back[source_index][target_index] = best_action

    # 4. backtrack to find the optimal alignment
    # start from the bottom-right corner of the table and follow the actions backwards (using back pointers) to reconstruct the alignment
    alignment: list[tuple[int | None, int | None]] = []
    source_index, target_index = source_size, target_size
    while source_index or target_index:
        action = back[source_index][target_index]
        if action == "pair":
            source_index -= 1
            target_index -= 1
            alignment.append((source_index, target_index))
        elif action == "delete":
            source_index -= 1
            alignment.append((source_index, None))
        else:
            target_index -= 1
            alignment.append((None, target_index))

    # alignment was built backwards, so reverse it to get the correct order
    alignment.reverse()
    return alignment



######### Select candidate pairs #########
#From one hinglishNorm sentence (orig, normalised), extract the (word, normalised word) pairs
# input: one row of hinglishNorm corpus
    # {inputText, tags, normalizedText}
def _candidate_pairs(row: Row) -> Iterable[tuple[str, str]]:
    # 0. clean up and set up
    # clean and tokenize the input and normalized text
    source = [_clean_token(token) for token in row["inputText"].split()]
    target = [_clean_token(token) for token in row["normalizedText"].split()]

    # clean tags: remove whitespace and convert to lowercase
    tags = [str(tag).strip().casefold() for tag in row["tags"]]

    # Tags describe input words. 
    # thus if no of tags =/= no of input words, then this is a wrong data. so skip it  
    if len(source) != len(tags):
        return

    # 1. align the corresponding source and target words
    aligned_pairs = _align_tokens(source, target)

    # 2. for each aligned pair, check if it is a valid candidate for normalization
    for source_index, target_index in aligned_pairs:
        
        # A. source or target word is missing (i.e., insertion or deletion). not a valid pair
        if source_index is None or target_index is None:
            continue
        
        # for a word: all possible spellings are k/a variants, and the standard spelling is k/a "canonical"
        variant = source[source_index]
        canonical = target[target_index]
        
        # B. source word is not tagged as Hindi. not valid!
        if tags[source_index] != _HINDI_TAG:
            continue

        # C. source and target words are the same. not valid!
        if variant == canonical:
            continue

        # D. one of the words is non-alphabetical, acronym, or multiword expansions. Not valid
        if len(variant) < 2 or len(canonical) < 2:
            continue
        if not variant.isalpha() or not canonical.isalpha():
            continue

        # their (normalised) edit distance is too high. not valid!
            # eg: "achha" and "bahut" are too different to be considered spelling variants of each other
        if _normalized_distance(variant, canonical) > _MAX_PAIR_DISTANCE:
            continue

        # if it passes all the above checks, then it is a valid candidate pair. yield it
        yield variant, canonical
        #These filters favor precision. It is better to miss a few valid variants than to introduce many incorrect normalization rules.



######### Build the normalization map #########
# 1. select the standardised spelling for each word
def _choose_direct_mappings(rows: Iterable[Row]) -> tuple[dict[str, str], Counter[str]]:
    """Select an unambiguous majority normalization for each observed variant."""
    evidence: dict[str, Counter[str]] = defaultdict(Counter)
    canonical_frequency: Counter[str] = Counter()

    for row in rows:
        canonical_frequency.update(_clean_token(token) for token in row["normalizedText"].split())
        for variant, canonical in _candidate_pairs(row):
            evidence[variant][canonical] += 1

    direct: dict[str, str] = {}
    for variant, counts in evidence.items():
        ranked = counts.most_common()
        winner, winner_count = ranked[0]
        total = counts.total()
        tied = len(ranked) > 1 and ranked[1][1] == winner_count
        if tied or winner_count / total < _MIN_WINNER_SHARE:
            continue
        direct[variant] = winner
    return direct, canonical_frequency


# 2. Ensure normalisation is idempotent 
def _collapse_chains(direct: dict[str, str], canonical_frequency: Counter[str]) -> dict[str, str]:
    """Resolve a -> b -> c chains and cycles into an idempotent final map."""
    collapsed: dict[str, str] = {}

    for start in direct:
        path: list[str] = []
        position: dict[str, int] = {}
        current = start

        while current in direct and current not in collapsed:
            if current in position:
                cycle = path[position[current]:]
                # Cycles reflect conflicting corpus evidence.  Choose the form
                # most often written by annotators; lexical order breaks ties.
                terminal = min(cycle, key=lambda token: (-canonical_frequency[token], token))
                for token in cycle:
                    collapsed[token] = terminal
                break
            position[current] = len(path)
            path.append(current)
            current = direct[current]

        terminal = collapsed.get(current, current)
        for token in reversed(path):
            if token not in collapsed:
                collapsed[token] = terminal

    # Canonical outputs must be fixed points.  Omitting identity entries also
    # keeps the table small and makes the property visually obvious.
    return {variant: canonical for variant, canonical in collapsed.items() if variant != canonical}

  
# 3. Build the final normalization map
def _build_normalization_map(rows: Iterable[Row]) -> dict[str, str]:
    direct, canonical_frequency = _choose_direct_mappings(rows)
    return _collapse_chains(direct, canonical_frequency)


NORMALIZATION_MAP = _build_normalization_map(ROWS)


def normalization_natural_lang(word: str) -> str:
    """Return hinglishNorm's human-annotated standard spelling for ``word``.

    Only aligned one-token substitutions tagged ``Hindi`` upstream are used.
    When one variant has several proposed normalizations, a unique candidate
    must hold at least 60% of its evidence; otherwise the word is left alone.
    Chains are collapsed while the map is built, so this function is
    idempotent: ``f(f(word)) == f(word)``.  For example, if the corpus supports
    ``nahin -> nahi``, the function returns ``nahi`` for ``nahin``.  Unknown,
    ambiguous, numeric, or internally punctuated words are returned unchanged.

    Args:
        word: One lowercase Hindi token, with edge punctuation already removed
            by the harness.

    Returns:
        The lowercase canonical spelling, or ``word`` unchanged.
    """
    key = _clean_token(word)
    return NORMALIZATION_MAP.get(key, word)


if __name__ == "__main__":
    for _word in ["achha", "bahut", "nahin", "kyun", "pyaar"]:
        print(_word, "->", normalization_natural_lang(_word))


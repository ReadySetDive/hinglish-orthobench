# variants

Four functions that respell one Hindi word at a time. The harness (not written yet) will apply them token by
token to the SentiMix test set to build normalized and respelled copies, then score every model on each copy.

| Function | File | Owner | Direction | Source of spellings |
|---|---|---|---|---|
| `normalization_rule_based` | `normalization_rule_based.py` | @vaibhav | toward a standard form | hand-written rules |
| `denormalization_rule_based` | `denormalization_rule_based.py` | @vraj | toward a rarer form | hand-written rules |
| `normalization_natural_lang` | `normalization_natural_lang.py` | @samruddhi | toward a standard form | hinglishNorm |
| `denormalization_natural_lang` | `denormalization_natural_lang.py` | @medini | toward a rarer form | hinglishNorm |

## The contract, same for all four

**Signature.** `f(word: str) -> str`. Always returns a string. Never returns `None`, never raises.

**Input.** One SentiMix token that the harness has tagged as Hindi (`Hin`) and lowercased. Leading and trailing
punctuation is stripped before the call, but the token can still contain digits, apostrophes or internal
punctuation (`nhi2`, `kyu.n`). Return anything you don't handle unchanged.

**Output.** The new spelling, lowercase, or the input unchanged if nothing applies.

**Normalizers are idempotent**: `f(f(w)) == f(w)`. **Denormalizers move one step per call**: `f(f(w))` is a
two-step respelling, rarer than `f(w)`.

**Randomness.** If you need it, use the global `random` module (`random.random()`, `random.choice(...)`) and
nothing else: no numpy random, no `random.Random()` instance of your own, no seeding inside your function.
The harness seeds `random` once per run; that is what makes results reproducible.

**Data.** `from data import load_hinglishnorm`, call it once at module level, build whatever lookup you need
right there. The whole dataset is a few MB. Read nothing else from disk.

**Side effects.** None. No printing, no file writes. The function runs tens of thousands of times per test set.

**Where things live.** Keep helpers in your own file; the harness imports only the public function. Say in the
docstring what rules or data you use, what you leave alone, and one example.

## Checking your work

From the repo root, `uv run python -m variants.normalization_rule_based` (your file's name) seeds `random` and
prints a few words through your function. Until the harness exists, that plus the two properties above
(idempotent, or one step per call) is the test.

## References

- Das et al. 2022, *AdvCodeMix: Adversarial Attack on Code-Mixed Data*. https://arxiv.org/abs/2111.00350.
  The reference point for rule-based perturbations (phonetic swaps, vowel drops, letter repeats).
- Makhija, Kumar & Gupta 2020, *hinglishNorm*. https://aclanthology.org/2020.coling-industry.13. The attested
  spellings. `inputText` is what a person wrote, `normalizedText` is the annotators' standard form.

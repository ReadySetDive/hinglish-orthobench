# Rafts

A raft is the set of spellings of one Hindi word. Denormalization swaps a word for another spelling in its raft, so a
spelling that is a different word (or English) in a raft swaps the word, not the spelling. The aim is a good set of
respellings, not a complete one.

## Rules (`rafts/build.py`)

1. **hinglishNorm, share over 50%.** Keep a written → normalized change only if it is over half of all annotations of
   the written spelling, unchanged ones included. Without it, frequent split decisions join different words at any
   count: `he → hai` (30 changes, 42%), `mai → main` (66, 48%).
2. **hinglishNorm, at least 4 changes.** Fewer is about as likely an annotator's slip. At 3, `hmm → ham`,
   `aapne → apane`, `wah → vah` and `bete → baithe` get through.
3. **Dakshina, share over 50%.** A romanization belongs to the Devanagari word holding most of its annotations. No
   minimum: most romanizations come from 1 to 3 annotators.
4. **Pool, hinglishNorm first.** Dakshina romanizations that hinglishNorm has are skipped, so Dakshina only adds rafts
   for words hinglishNorm lacks and never joins a hinglishNorm raft. Letting them link joins different words through
   a shared spelling: `nayi` ("new") into nahi, `key` into ki, `bhoot` ("ghost") into bahut, `chai` ("tea") into
   chahiye, `aapne` into apne.
5. **English out, after pooling.** Remove spellings hinglishNorm tags "Looks Good" (correct English) more often than
   "Hindi". After pooling so that removing `are` does not split `arre arey aree`. Costs some real Hindi spellings that
   are also English words (`is`, `use`, `the`).
6. **Drop rafts left with one spelling.** Nothing to swap in.

A spelling's share in its raft is how often people produced it: as hinglishNorm's written or normalized form (an
unchanged pair once), or as Dakshina annotators.

## Result

14,349 rafts; 2,979 used in SentiMix, covering 43.7% of its Hindi-tagged words (the earlier, looser rules: 57.7%).
Among the rafts of the 100 most frequent words one holds a different word (`maa maan ma`), against 24 before. The
largest raft SentiMix uses has 6 spellings (`nahin nhi ni nahi nai nehi`). Some frequent words have no raft
(`ko ka ye jo tha tu`).

## Reviewing (`results/rafts/screen.html`)

Built by `python -m rafts.screen`; one file, opens offline. It browses tangles (everything any hinglishNorm change or
Dakshina pairing links, before rules), largest first, and colours the rafts the rules make inside each. It starts on
the rules above, marked as Matt's pick; rules can be turned off, changed or dragged into another order, and the page
shows what differs. Rules above the pooling card act on single links, rules below it on finished rafts.

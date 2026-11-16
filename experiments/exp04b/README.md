# exp04b: exp04's class-2 rankers on rare natural products

**Status: done. Decision: analog transfer is the class-2 ranker. The COCONUT prior's exp04 lead was a selection artefact.**

- Parent exp04. No method parameter was changed, only the query set (`config.json`). Run with `python experiments/exp04/run.py experiments/exp04b`.
  The runner now takes a config directory and canonicalizes any same-composition candidates missing from the key cache. For np_class2
  everything was already cached, so exp04's numbers are unaffected.
- `rare_np_class2` (splits_v4): 500 molecules with spectra in exactly one non-Enveda library, NP-likeness ≥ 1.0 (median 1.81, against 1.42 for
  np_class2), mass median 408 Da, InChIKey14 in COCONUT. Queried with their own **non-timsTOF** spectra (2,318; median 2 per molecule) and
  fully removed from the reference. v3 sets are unchanged inside v4, and 35 tests pass.
- Runtime 2,016 s, of which 791 s was canonicalizing 42,169 newly needed COCONUT keys, plus the official scoring. Peak 2.3 GB.

## Results (MRR@25; median 40.5 distinct COCONUT candidates; recall@pool 0.944)

| Ranker | np_class2 (exp04, common NPs) | **rare_np_class2** | R@1 | R@25 |
|---|---:|---:|---:|---:|
| random | 0.142 | 0.137 | 0.058 | 0.522 |
| mass | 0.185 | 0.192 | 0.098 | 0.572 |
| coconut_prior | **0.551** | **0.257** | 0.138 | 0.690 |
| analog_top1 | 0.413 | 0.323 | 0.202 | 0.700 |
| analog_max | 0.509 | 0.395 | 0.256 | 0.770 |
| **analog_wmean** | 0.498 | **0.400** (official 0.400) | 0.272 | 0.764 |

Paired difference analog_max − prior on the rare set: **+0.138 ± 0.018**, which is significant. On np_class2 it was −0.042 and not significant.

## Interpretation

1. **The COCONUT prior mostly measured "this is a famous compound".** It halves on rare natural products (0.551 → 0.257), just as the
   class-1 popularity prior did on e180_class1 (0.867 → 0.236). The hidden test set comes from complex extracts, includes novel and
   unpublished molecules, and is closer to the rare set. **The prior must not be weighted using np_class2.**
2. **Analog transfer degrades much less** (0.509 → 0.400). Part of the drop is that these queries have fewer spectra (median 2, against 4) and come from mixed instruments.
3. **It's still bimodal.** Analog transfer scores 0.64 when the best neighbour has Tanimoto ≥ 0.7 (177 molecules) but only 0.14 when it's below 0.3
   (180 molecules, 36%). In that low bucket the prior (0.25) is marginally better. A fusion that leans on the prior *only* when the neighbours are weak is
   the natural next step (exp05). It must be selected on rare_np_class2 and checked on np_class2, not the other way round.
4. **Recall@pool is 0.944, not 0.996.** These queries have noisier, non-timsTOF precursor masses, so a 10 ppm window misses about 5%. On timsTOF this is less
   of an issue (exp01: coverage 1.0 at 10 ppm), but it argues for keeping a 20 ppm fallback.

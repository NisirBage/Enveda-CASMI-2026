# exp03: COCONUT candidate-pool coverage (no ranking)

**Status: done. Decision: adopt COCONUT as the class-2 candidate source. Next is a class-2 ranker.**

- Design (pre-registered): `config.json`. Code: `run.py`, `scripts/build_coconut_index.py`, `splits_v3` (adds `np_class2`).
- COCONUT release 2026-11 (CC0): `coconut_csv_lite-11-2026.zip`, sha256 in `data/interim/coconut_manifest.json`.
  738,793 entries. 4 don't parse. 4,247 salts/solvates were reduced to their largest fragment, because a salt's InChIKey never matches.
  That leaves 477,224 distinct fast InChIKey14s, and only 26,233 of them are also training structures.
- Runtime 757 s. Peak 1.1 GB. 47,853 same-composition candidates were canonicalized exactly (mean 51 ms, **0 failures**).
  OpenBLAS memory warnings in the workers didn't affect any result. Keys are cached in `data/interim/coconut_scoring_keys.parquet`.

## Results (answer in pool, exact official scoring key)

| Query set | Window | Train pool | COCONUT coverage | COCONUT pool median (p90, max) entries |
|---|---|---:|---:|---|
| **np_class2** (250 NPs, all answer spectra removed) | 5 ppm | 0 | 0.972 | 58.5 |
| | **10 ppm** | 0 | **0.996** | 75.5 (285, 907) |
| | 20 ppm | 0 | 0.996 | 92.5 |
| p1_random / p1_nplike / p2_nplike | 10 ppm | 0 | **0.000** | 29 / 41 / 39 |
| np_class1 (sanity check) | 10 ppm | 1.000 | 0.996 | 75.5 |

Coverage by mass bin (np_class2, 10 ppm) is 1.00 / 0.99 / 1.00 / 1.00. The single miss (GFNANZIMVAIWHM, 394.18 Da) isn't in COCONUT at any mass.
Pool counts are COCONUT rows, so stereoisomers are counted separately. The distinct-structure pool is about 20% smaller.

## Interpretation

1. **COCONUT reaches natural-product answers that have no spectra.** On np_class2 the train-only pool gets 0%, and COCONUT gets 99.6%.
   This is an **upper bound** for the hidden class 2. np_class1/2 are "deliberately common" natural products, and the host says class-2 structures
   are in PubChem *or* COCONUT, so some will be PubChem-only.
2. **COCONUT doesn't help drug-like novel molecules** (0% on all p* sets). This is expected: they're screening compounds.
   They remain a weak proxy for the hidden test set, which is natural-product-like.
3. **The bottleneck moves to ranking.** There are about 60–75 isobaric COCONUT candidates per molecule, none of them with reference spectra.
   Random order would give an MRR of about 0.06. The ranker has to score structures against spectra without a library spectrum for the candidate.
4. **Cost on Kaggle:** precomputing official keys for all 477k structures would take hours (mean 51–194 ms each). For submission, dedup can use the
   fast key, which differs from the scoring key for only about 1.6% of training structures. Guesses are scored by the official metric regardless.

## Next

exp04 is a class-2 ranker on np_class2. Spectral matching finds the most similar *training* molecules, and COCONUT candidates are ranked
by structural (fingerprint) similarity to those neighbours, weighted by spectral score. It's cheap and needs no trained model.
Baselines: random, mass, and COCONUT popularity (number of COCONUT entries/stereoisomers per key) as a prior.

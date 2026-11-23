# exp16b: fragmentation-score reranking — corrected protocol (class-1-guarded selection, fresh evaluation)

**Status: done. Pre-registered decision rule MET for LIN_0.5** (sub002 score + 0.5 × fragment-explanation score):
fresh evaluation E2 at P050 +0.060 ± 0.015 (4.1 SE) and at P070 +0.040 ± 0.014; class-1 changes within the limit on all three
guards (E1 +0.002, np_class1 −0.007, e180_class1 +0.013). Validation only — no submission built, no leaderboard claim.

- Pre-registration `config.json` sha256 `fe71e0ce…` (unchanged). Code `run.py`; fragment score and rule grid exactly exp16's
  (`src/casmi/fragments.py`). Outputs `results.json`, `per_molecule.csv`, `sets.json`, `run.log`. Runtime 2,449 s (4 workers), peak 2.3 GB.

## What changed from exp16 (protocol only)
1. Rule selection had to pass a class-1 tuning guard (G1: lose ≤ 0.01) before the class-2 tuning objective (T) was applied.
2. The decision used new molecules: E2 (class 2, family-disjoint from T) and E1 (class 1), never seen by any fragment rule.

## Integrity
- T's exclusion set recomputed to exactly exp16's hash (`4274a7ee…`, 12,831 keys).
- R0 reproduces `pipeline2.merge` (sub002) on all 9 sets.
- G1 / E1: 300 molecules each (1,920 / 1,780 query spectra), disjoint, from a pool of 7,117 molecules with spectra in ≥ 2 public
  libraries; only the query library's rows were removed, so the answer stays a training candidate (98% in both).
- E2: 300 molecules from 6,204 eligible class-2 molecules family-disjoint from T (no T answer at Tanimoto ≥ 0.5). References:
  P050 removed 3,241 keys (`667d5ddc…`), P070 826 keys (`7deb8c47…`); no excluded key among neighbours or training candidates;
  nearest listed remaining relative 0.496 (P050) and 0.699 (P070).

## Results (MRR@25)

| Set | R0 (sub002) | RANK_0.25 | RANK_0.5 | RANK_0.75 | **LIN_0.5** | LIN_1.0 | LIN_2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T_P050 (tuning, class 2) | 0.252 | 0.295 | 0.296 | 0.272 | **0.289** | 0.281 | 0.274 |
| G1 (tuning guard, class 1) | 0.829 | 0.424 | 0.528 | 0.640 | **0.827** | 0.813 | 0.732 |
| **E2_P050 (primary)** | 0.245 | 0.281 | 0.283 | 0.270 | **0.305** | 0.302 | 0.290 |
| E2_P070 | 0.313 | 0.299 | 0.320 | 0.325 | **0.353** | 0.334 | 0.304 |
| E1 (class-1 guard) | 0.826 | 0.419 | 0.520 | 0.625 | **0.828** | 0.812 | 0.737 |
| np_class1 (guard) | 0.830 | 0.452 | 0.582 | 0.690 | **0.823** | 0.785 | 0.677 |
| e180_class1 (guard) | 0.891 | 0.773 | 0.816 | 0.862 | **0.904** | 0.901 | 0.888 |
| A_P050 (seen in exp16; report only) | 0.268 | 0.338 | 0.332 | 0.316 | 0.338 | 0.330 | 0.318 |
| A_P070 (seen; report only) | 0.370 | 0.361 | 0.401 | 0.398 | 0.409 | 0.392 | 0.356 |

Selection: rules within 0.01 of R0 on G1 were R0 and LIN_0.5 only (LIN_1.0 −0.016; rank blends −0.19 to −0.40); LIN_0.5 had the higher
tuning MRR (0.289 vs 0.252).

## Decision (pre-registered)
| Criterion | Value | Met |
|---|---|---|
| E2_P050 gain > 2 paired SE | +0.060 ± 0.015 (108 better / 47 worse) | yes |
| E2_P070 gain ≥ 0 | +0.040 ± 0.014 | yes |
| loss ≤ 0.01 on E1 / np_class1 / e180_class1 | −0.002 / +0.007 / −0.013 (negative = gain) | yes |

Rank-1 counts on E2_P050: 60 vs 45 for R0 (of 300).

## Caveats
- E2, E1, G1 and T use public-library (non-timsTOF) spectra; no fresh timsTOF NP molecules exist. On the timsTOF NP examples
  (population A, seen in exp16) the effect has the same size (+0.071 at P050), which is supportive but not independent.
- The gain is on COCONUT-reachable class 2 at low proximity. It does nothing for molecules outside the databases (class 3).
- Rough expectation, not a claim: with the exp14 shares (COCONUT class 2 ≈ 0.22–0.27) and a P050–P070 profile, +0.04 to +0.06 on that
  share is about **+0.01 to +0.015 on the public leaderboard** — at or below single-submission noise (paired SD ≈ 0.016–0.018).
  A leaderboard test can confirm a large effect but not resolve one this small.

## Next step (needs approval)
Build sub005 = sub002 + LIN_0.5 locally: precompute fragment masses offline for every possible candidate (COCONUT + training structures)
so inference stays RDKit-free, verify equivalence with this experiment's rankings, run the offline simulation, then decide on one
pre-specified leaderboard submission.

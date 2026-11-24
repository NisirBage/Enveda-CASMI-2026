# exp18: learned pairwise reranker over sub002 candidates (RDKit-free fragment features), against sub005

**Status: done. Pre-registered decision rule MET**, with a modest primary margin: fresh E3 at P050 +0.037 ± 0.014 over sub005
(2.6 SE), P070 +0.023 ± 0.014, and no class-1 loss on any guard (E4 +0.004, np_class1 +0.032, e180_class1 +0.004).
Validation only — no submission built, no leaderboard claim.

- Pre-registration `config.json` sha256 `3d17b635…` (unchanged). Code: `src/casmi/rerank_features.py` (features + PairwiseLogistic;
  `tests/test_rerank_features.py`), `run.py`. Outputs: `results.json`, `cv.json`, `model.json`, `per_molecule.csv`, `sets.json`, `run.log`.
  Runtime 7,810 s (4 workers), peak 3.2 GB.

## Integrity
- New sets (all disjoint, sampled by hash): E3 300 class-2 molecules (2,790 spectra), E4 300 class-1 (1,826), training TR2a 600 at P050
  (5,740), TR2b 600 at P070 (5,779), TR1 600 class-1 (3,720). E3/E4 are family-disjoint from every T/G1/E1/E2 answer (18,703 blocked keys);
  all training molecules are family-disjoint from E3/E4 (3,363 blocked keys).
- Masked references: no excluded key among neighbours or training candidates (TR2a 14,502, TR2b 7,020, E3 P050 1,919, E3 P070 596 keys removed).
- The sub005 baseline rebuilt from the feature matrix equals the deployed `casmi.fragrank.rerank_lin` on all 5 evaluation sets
  (top-25 lists identical); features reuse the exp17 fragment asset, so no new fragmentation.
- Training: 3,300 queries (TR2a, TR2b, T, E2 P050/P070, TR1, G1, E1), 3,177 with the answer in the pool (fast-key label).

## Selection (5-fold CV grouped by molecule)
| L2 | CV class-2 MRR | CV class-1 MRR | sub005 class 2 / class 1 (same queries) |
|---:|---:|---:|---|
| 0.01 | 0.3446 | 0.8430 | 0.3157 / 0.8223 |
| 0.1 | 0.3446 | 0.8430 | |
| 1 | 0.3442 | 0.8430 | |
| 10 | 0.3445 | 0.8430 | |
| **100 (selected)** | **0.3450** | **0.8435** | |

All strengths pass the class-1 guard; the choice barely matters. Final weights (standardized features): base +0.86, is_coconut −0.34,
abs_ppm −1.45, f_sqrt +1.01, f_count −0.72, f_int +0.21, f_noshift +0.46, f_top5 +0.23, log_nfrag −1.03, pct_base +0.32, pct_fsqrt +0.50.
The model mainly adds a mass-accuracy term and a penalty on fragment-rich (large, flexible) candidates that explain peaks by chance.

## Fresh evaluation (official-key matching; Δ = model − sub005 ± paired SE)
| Set | sub005 | model | Δ | better / worse | rank 1 (sub005 → model) |
|---|---:|---:|---|---|---|
| **E3 P050 (primary)** | 0.310 | 0.347 | **+0.037 ± 0.014** | 92 / 66 | 59 → 73 |
| E3 P070 | 0.342 | 0.365 | +0.023 ± 0.014 | 82 / 77 | 65 → 77 |
| E4 (class 1) | 0.904 | 0.909 | +0.004 ± 0.009 | 17 / 10 | 262 → 262 |
| np_class1 (timsTOF, guard) | 0.823 | 0.855 | +0.032 ± 0.013 | 38 / 15 | 187 → 195 |
| e180_class1 (timsTOF, guard) | 0.904 | 0.907 | +0.004 ± 0.005 | 18 / 11 | 425 → 426 |

## Decision (pre-registered)
| Criterion | Value | Met |
|---|---|---|
| E3 P050 gain > 2 paired SE | +0.037 > 0.029 | yes (2.6 SE) |
| E3 P070 gain ≥ 0 | +0.023 | yes |
| loss ≤ 0.01 on E4 / np_class1 / e180_class1 | gains of +0.004 / +0.032 / +0.004 | yes |

## Caveats
- The primary margin is modest (2.6 SE), and the P070 gain alone is not significant (1.6 SE); the effect is about 60% of exp16b's step.
- Fresh sets are public-library (non-timsTOF) spectra; np_class1 (timsTOF) improves too, which is supportive but a guard, not the test.
- Rough leaderboard expectation (not a claim): sub005's +0.047 came from a ~+0.06 validation step; this step is ~+0.03–0.04, so on the
  order of +0.02 to +0.03 if it transfers the same way — at or near single-submission noise.

## Next step (needs approval)
Build sub006 = sub002 candidates re-ranked by this model (features from the fragment asset; `model.json` coefficients; RDKit-free),
verify equivalence with this run's rankings, simulate offline, and decide on one pre-specified leaderboard submission.

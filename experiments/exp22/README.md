# exp22: spectrum → Morgan-fingerprint model (numpy MLP) as reranker features, against sub006

**Status: done. Pre-registered decision rule NOT MET**, narrowly, on criterion 1 (E8 P050 gain > 2 paired SE): gain +0.0073 ± 0.0037,
z = 1.98 (unrounded from `per_molecule.csv`: +0.007265, SE 0.003661). Criteria 2 and 3 pass. Validation only: no submission built.

- Pre-registration `config.json` sha256 `af282e1702c71e885b5a9d2c28dbf41ad89bc817e8ce9937a10ccf59a8f1863d`, written 2026-12-03 before any
  training or scoring and unchanged. Not committed before the run; the hash is recorded in `fp_training.json` and `results.json`.
- Code: `run.py` (stages sets / store / score / main), `train_fp.py`, `src/casmi/fpmodel.py`.
- Outputs: `sets.json`, `fp_training.json`, `cv.json`, `model.json`, `results.json`, `per_molecule.csv`; logs `store.log`, `train_fp.log`,
  `score.log`, `main.log`. Fingerprint weights: `data/processed/exp22/fp_model.npz` (sha256 `fbab3448…`).

## Sets and leakage
- E8: 451 COCONUT molecules (the whole remaining fresh pool, family-disjoint at Tanimoto ≥ 0.5 from every earlier set), 2,821 query rows;
  masks P050 (primary; 1,095 excluded keys) and P070 (554). 0 excluded keys among neighbours or training candidates.
- E9: 300 class-1 molecules (≥ 2 libraries), 1,879 rows.
- Fingerprint-model leakage block: 22,299 keys (answers of T, E2, E3, TR2a, TR2b, E6, E8 and all relatives ≥ 0.5) and 16,377 class-1 query
  rows (TR1, G1, E1, E4, E7, E9, np_class1, e180_class1).
- sub006 rebuilt from this run's features equals the deployed `rerank_model` on E8 P050/P070, E9, np_class1 and e180_class1.
- Candidate fingerprints missing: 0 (training) and 0 (COCONUT).

## Fingerprint model
1,805,456 training spectra (251,867 molecules, ≤ 32 per molecule), 36,868 monitor spectra. 8 epochs, 9,322 s, peak 714 MB.

| epoch | lr | train BCE | monitor BCE | monitor Tanimoto (thresholded) |
|---|---|---|---|---|
| 1 | 1e-3 | 0.0747 | 0.0711 | 0.237 |
| 2 | 1e-3 | 0.0693 | 0.0694 | 0.247 |
| 3 | 1e-3 | 0.0677 | 0.0687 | 0.253 |
| 4 | 1e-3 | 0.0666 | 0.0683 | 0.258 |
| 5 | 1e-3 | 0.0660 | 0.0681 | 0.260 |
| 6 | 1e-3 | 0.0655 | 0.0680 | 0.261 |
| 7 | 3e-4 | 0.0645 | 0.0675 | 0.265 |
| 8 | 3e-4 | 0.0642 | **0.0674** | 0.265 |

The selected epoch is 8. The monitor loss was still falling, so the model is not converged. It is a modest predictor: a thresholded
Tanimoto of 0.265.

## Selection (5-fold CV grouped by molecule; 5,100 training queries, 4,902 with the answer in the pool)
| L2 | CV c1 | sub006 c1 | CV c2 | sub006 c2 |
|---|---|---|---|---|
| 1 | 0.8573 | 0.8606 | 0.3445 | 0.3408 |
| 10 | 0.8577 | 0.8606 | 0.3442 | 0.3408 |
| 100 | 0.8576 | 0.8606 | 0.3447 | 0.3408 |
| 1000 | 0.8574 | 0.8606 | **0.3462** | 0.3408 |

All four strengths qualify. L2 = 1000 is selected. Weights on the new features: fp_tani +0.147, fp_ll −0.185, pct_fptani −0.085 (standardized;
the features are correlated with each other and with the base features).

## Evaluation (final model vs sub006, official-key matching)
| set | n | sub006 | exp22 | gain ± SE | better / worse | rank 1 (sub006 → exp22) | answer fp_tani rank (median) |
|---|---|---|---|---|---|---|---|
| **E8 P050** | 451 | 0.2703 | 0.2775 | **+0.0073 ± 0.0037** | 74 / 48 | 73 → 77 | 22 |
| E8 P070 | 451 | 0.2804 | 0.2903 | +0.0099 ± 0.0038 | 82 / 44 | 77 → 82 | 22 |
| E9 | 300 | 0.8478 | 0.8466 | −0.0011 ± 0.0050 | 4 / 17 | 244 → 245 | 11 |
| np_class1 | 250 | 0.8553 | 0.8565 | +0.0012 ± 0.0066 | 9 / 18 | 195 → 197 | 5 |
| e180_class1 | 500 | 0.9074 | 0.9065 | −0.0009 ± 0.0032 | 8 / 11 | 426 → 425 | 2 |

Decision: (1) E8 P050 gain > 2 SE: **false** (z 1.98). (2) E8 P070 loss ≤ 0.01: true (it gains). (3) Class-1 losses ≤ 0.01: true.
**Rule not met.** The descriptive mixture estimate, with exp15 shares, is +0.002.

## Reading
- The direction is consistent: the class-2 gain shows in CV (+0.005), E8 P050 and E8 P070 (z 2.6), with more queries improved than worsened.
  Class 1 is neutral within noise. The size is small, about +0.007 to +0.010 MRR on COCONUT class 2. Weighted by the class-2 share, that
  is about +0.002 on the leaderboard, below the LB resolution seen so far (sub005/006/007 at 0.284–0.285).
- The primary criterion missed by a hair. Per the pre-registration, this is a null result. The threshold is not reinterpreted after the
  fact, and the run is not re-run with tuned settings to cross it.
- Possible follow-ups (new pre-registration needed): a longer-trained or larger fingerprint model, since the monitor loss was still
  decreasing. Any further fresh evaluation set would be small, because the family-disjoint COCONUT pool is now used up by E8.

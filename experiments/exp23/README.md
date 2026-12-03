# exp23: exp22's fingerprint model trained longer (epochs 9–20), second look at E8 with a 2.5 SE bar

**Status: done. Pre-registered decision rule NOT MET.** The E8 P050 gain over sub006 fell to +0.0051 ± 0.0040 (z 1.29, against a bar of
2.5), lower than exp22's +0.0073 (z 1.98). Criteria 2 and 3 pass. No submission was built. As pre-registered, no further fingerprint
variant is evaluated on E8.

- Pre-registration `config.json` sha256 `8e885cec51815872b29d63e7a28d19b52bcba62c0d638a713effe75f29290a44`, written 2026-12-03 after
  exp22's result and before any exp23 training or scoring, and unchanged.
- Code: `train_fp.py` and `run.py`, which are exp22's scripts with exp23 paths. Changes:
  - training resumes from exp22's epoch 8 and continues the learning-rate schedule;
  - evaluation reuses exp22's scored caches, sets and 11 base features;
  - the decision uses unrounded gain and SE and Z_BAR 2.5.
- Outputs: `fp_training.json`, `cv.json`, `model.json`, `results.json`, `per_molecule.csv`; logs `train_fp_part1.log`, `train_fp.log`,
  `main.log`. Fingerprint weights: `data/processed/exp23/fp_model.npz` (sha256 `a108eded…`).

## Run notes
Training stopped without an error at 18:42 IST on 2026-12-03, during epoch 15 (`train_fp_part1.log`), most likely from a sleep or power
event. It was resumed from the epoch-14 checkpoint (`train_fp.log`). Shuffling and dropout are seeded per epoch, so the resumed run equals an
uninterrupted one. Same training data and block as exp22: 1,805,456 training and 36,868 monitor spectra, 22,299 blocked keys and 16,377
blocked rows.

## Fingerprint model (monitor set)
| epoch | lr | monitor BCE | thresholded Tanimoto |
|---|---|---|---|
| 8 (exp22 selected) | 3e-4 | 0.06744 | 0.2649 |
| 12 | 3e-4 | 0.06734 | 0.2666 |
| 14 | 3e-4 | 0.06728 | 0.2660 |
| 16 | 3e-4 | 0.06728 | 0.2679 |
| 17 | 1e-4 | 0.06719 | 0.2683 |
| **19** | 1e-4 | **0.06717** | — |
| 20 | 1e-4 | 0.06717 | 0.2684 |

Epoch 19 is selected. That is a modest improvement over exp22: monitor BCE −0.0003 and thresholded Tanimoto +0.003.

## Selection (5-fold CV, same queries as exp22)
| L2 | CV c1 | CV c2 | sub006 c1 / c2 |
|---|---|---|---|
| 1 | 0.8572 | 0.3453 | 0.8606 / 0.3408 |
| 10 | 0.8572 | 0.3454 | |
| 100 | 0.8572 | 0.3454 | |
| 1000 | 0.8566 | **0.3465** | |

All strengths qualify, and L2 = 1000 is selected. Compared with exp22 (0.3462), the class-2 CV score is essentially unchanged.

## Evaluation (final model vs sub006, official-key matching, unrounded gain and SE)
| set | n | sub006 | exp23 | gain ± SE | z | better / worse | exp22 gain |
|---|---|---|---|---|---|---|---|
| **E8 P050** | 451 | 0.2703 | 0.2754 | **+0.0051 ± 0.0040** | 1.29 | 75 / 50 | +0.0073 |
| E8 P070 | 451 | 0.2804 | 0.2903 | +0.0098 ± 0.0041 | 2.42 | 85 / 42 | +0.0099 |
| E9 | 300 | 0.8478 | 0.8469 | −0.0008 ± 0.0050 | −0.17 | 4 / 17 | −0.0011 |
| np_class1 | 250 | 0.8553 | 0.8585 | +0.0032 ± 0.0063 | 0.50 | 9 / 17 | +0.0012 |
| e180_class1 | 500 | 0.9074 | 0.9076 | +0.0002 ± 0.0030 | 0.05 | 9 / 10 | −0.0009 |

The sub006 baseline equals the deployed `rerank_model` on all 5 evaluation sets. Leakage checks: 0 excluded keys among neighbours or
training candidates. Missing candidate fingerprints: 0.

Decision:
1. E8 P050 gain > 2.5 SE: **false** (z 1.29).
2. E8 P070 loss ≤ 0.01: true.
3. Class-1 losses ≤ 0.01: true.

**Rule not met.** Descriptive mixture estimate: +0.0018.

## Reading
- Training longer improved the fingerprint model slightly, but the reranker gain did not grow. On E8 P050 it moved within noise
  (+0.0073 → +0.0051), and E8 P070 and CV class 2 stayed the same. The fingerprint features' contribution seems limited by the
  reranker's use of them, or by their overlap with the fragment and analog features, rather than by the model's convergence.
- Across exp22 and exp23 the fingerprint features give a small, consistent class-2 gain: about +0.005 to +0.010 MRR, z 1.3–2.6
  depending on the set and mask. Class 1 is neutral. That works out to about +0.002 on the leaderboard, too small to justify a
  submission under the pre-registered standard.
- The fingerprint line on E8 is closed, as pre-registered. Any new fingerprint work, such as a substantially larger model trained on HPC,
  would need a new, independent evaluation set.

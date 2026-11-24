# exp19: sub006 deployment — exp18's learned reranker, RDKit-free

**Implementation and equivalence experiment, not a new scientific experiment.** Reference: exp18 (commit `fe9ffb9`), model `model.json`
(sha256 `a388e9ab…`, L2 = 100). No feature, coefficient or ordering changed. **Status: identical to exp18 on all 5 evaluation sets;
offline simulation byte-identical. Local only — nothing uploaded, submitted or pushed.**

## Inference
`src/casmi/learnrank.py`: `load_model` (checks the feature list) → `rerank_model` = `casmi.rerank_features.candidate_features`
(fragments from the exp17 asset `fragments_v1`, spectra from `casmi.fragrank.query_spectra`) → `PairwiseLogistic.score` → order by
(score, |ppm|, hash) as exp18's `ranked_list`; top 25, padded as `pipeline2.merge`. Entry points: `scripts/make_submission6.py`,
`kaggle/casmi_submission_v6.py`; bundle `scripts/build_sub006_bundle.py` (+ `build_kaggle_bundle.py --system v6`). The bundle is sub005's
plus `rerank_model.json` (250 MB).

## Equivalence with exp18 (`equivalence.py --official` → `equivalence.json`, `equivalence.log`)
| Set | Queries | Feature matrices equal exp18's cache | Model ranks = exp18 committed | sub005 ranks = exp18 committed | Official MRR (deploy = exp18) |
|---|---:|---:|---:|---:|---:|
| E3 P050 | 300 | 300 | 300 | 300 | 0.3473 |
| E3 P070 | 300 | 300 | 300 | 300 | 0.3649 |
| E4 | 300 | 300 | 300 | 300 | 0.9086 |
| np_class1 | 250 | 250 | 250 | 250 | 0.8553 |
| e180_class1 | 500 | 500 | 500 | 500 | 0.9074 |

No discrepancy.

## Local submission and offline simulation (measured)
| | Local (`make_submission6.py`) | Simulated Kaggle (v6 notebook) |
|---|---|---|
| Molecules / guesses | 400 / 10,000 (7,953 training, 2,047 COCONUT); 0 fallback rows; all parse | same file |
| Time | 398 s (sub002 scoring 349; fragment load 2; reranking 47) | 582 s |
| Peak memory | 1.89 GB | 2.20 GB working set (2.64 GB commit) |
| Disk / environment | — | 0 temp bytes; 0.42 MB written; inputs unchanged; RDKit never loaded; network and subprocess blocked |
| `submission.csv` sha256 | `8cc705e2…` | **byte-identical** |

## Limitations
exp18's caveats apply: the primary validation margin is modest (2.6 SE); fresh sets are non-timsTOF; expected leaderboard gain over
sub005 roughly +0.02 to +0.03, at or near single-submission noise.

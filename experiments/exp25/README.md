# exp25: GPU-trained fingerprint models (Rachel HPC) as reranker features. Null at variant qualification

Pre-registration: `config.json` (sha256 053e15d5…, amended before anything was built). Baseline sub006.

## Fingerprint models (Rachel, NVIDIA L40, torch 2.4.1+cu121; acceptance job 31394 PASS)
| Variant | Parameters | Epochs (selected) | Monitor BCE | Thresholded Tanimoto | s/epoch | fp_model sha256 |
|---|---|---|---|---|---|---|
| V1_small [1024,1024] | 6.1M | 20 (20) | 0.06753 | 0.269 | 34 | 2882e47b59b4… |
| V2_wide [4096,4096] | 37.1M | 30 (28) | 0.06609 | 0.299 | 120 | 8eb1009a2cf6… |
| V3_deep [4096×3] | 53.9M | 30 (28) | 0.06496 | 0.311 | 143 | dc3719b13aec… |

exp23 reference: monitor BCE 0.06717, Tanimoto about 0.265 (exp22/23 monitor rows; exp25's rows also block E10 relatives, so approximate).
Jobs 31395–31397; weights fetched with sha256 verified against training.json.

## Reranker CV (5-fold grouped by molecule; 1,800 class-1 + 4,202 class-2 queries)
sub006 on the same queries: class 1 0.8606, class 2 0.3266. Qualification: each class at most 0.01 below sub006.

| Variant | L2 | CV c1 | CV c2 |
|---|---|---|---|
| V1_small | 1 / 10 / 100 / 1000 | 0.8457 / 0.8457 / 0.8456 / 0.8458 | 0.3415 / 0.3416 / 0.3411 / 0.3425 |
| V2_wide | 1 / 10 / 100 / 1000 | 0.8458 / 0.8459 / 0.8457 / 0.8462 | 0.3427 / 0.3427 / 0.3425 / 0.3446 |
| V3_deep | 1 / 10 / 100 / 1000 | 0.8443 / 0.8443 / 0.8443 / 0.8447 | 0.3427 / 0.3428 / 0.3425 / 0.3427 |

Every variant and L2 is 0.0144–0.0163 below sub006 on class 1, so none qualifies.

## Decision
**Null, as pre-registered: no qualifying variant.** No final model was fitted and **E10 was not evaluated** (no E10 outcome was computed or looked at).
No submission.

## Observations (not decisive)
- Class-2 CV gain over sub006 is +0.015 to +0.018, larger than exp22/23's (+0.004 to +0.006 on their training sets).
- The class-1 drop is new: exp22/23 were 0.857 in CV (−0.003) on the same 1,800 class-1 queries. It appears with all three
  variants, including V1, which is about exp23's quality, so it is more likely due to what else changed in exp25 (E8's 902 class-2
  queries added to reranker training; new fold assignment) than to the bigger fingerprint models. Not tested here.
- E10 (2,000 fresh COCONUT molecules) remains unused.

Files: `cv.json`, `results.json`, `main.out` (log). Training records: `data/processed/exp25/<variant>/{training,history}.json`.

## Diagnostic of the class-1 drop (exploratory, after the null; training sets only, E10 and guards not loaded)
`diag_c1/run_diag.py` (grid; `diag.json`, `diag.log`) and `diag_c1/mechanism.py` (`mechanism.json`, `mechanism.log`). The grid
reproduces exp22's CV (c1 gap −0.0032 at L2 1) and exp25's (V1, L2 1: −0.0149) exactly. The class-1 base features are identical in
every cache.

CV gap vs sub006 (class 1 / class 2), L2 1000, exp25 folds:

| Fingerprint model | exp22's 14 training sets | + E8 (exp25's 16) |
|---|---|---|
| exp22 | −0.0023 / +0.0060 | −0.0144 / +0.0168 |
| exp23 | −0.0023 / +0.0068 | −0.0146 / +0.0171 |
| V1_small | −0.0043 / +0.0073 | −0.0148 / +0.0159 |
| V2_wide | −0.0035 / +0.0075 | −0.0143 / +0.0180 |
| V3_deep | −0.0036 / +0.0071 | −0.0159 / +0.0162 |

- **Cause: adding E8 to reranker training, not the bigger fingerprint models.** The fold assignment does not matter (±0.001).
- **Mechanism: a class-prior shift.** E8 adds 902 class-2 queries, so class 2 grows from 65% to 70% of the training queries. In the
  full-data model, the `is_coconut` weight moves from −0.21 to −0.01 (exp23) or +0.04 (V3), and `f_top5` from 0.29 to 0.08. Class 1
  loses on TR1, G1 and E1. Class 2 gains on almost every earlier set as well as on E8.
- **So most of exp25's "+0.016 class-2 gain" is that trade, not better fingerprints.** With E8 left out, V2 and V3 add about
  +0.001 to +0.002 class-2 CV MRR over exp23, with the same class-1 cost (−0.003 to −0.004).
- **Whether the trade pays depends on the hidden test's class mix.** Relative to the reranker without E8, class 1 changes by about
  −0.012 and class 2 by about +0.009. That breaks even at a class-1 share of about 43% among answerable queries.

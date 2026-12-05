# exp26: exp25's GPU fingerprint models on E10, two pre-specified reranker arms

Pre-registration: `config.json` (sha256 1b339685…), written 2026-12-05 after exp25's null and its training-set diagnostic, before any E10
ranking. Baseline sub006. Nothing is retrained: exp25's V1/V2/V3 weights and feature caches are reused (sha-checked).

- **Arm A (no E8):** reranker trained on exp22's 14 sets. Keeps the class-1 prior. Judged on E10 P050 > 2.24 SE, with guards.
- **Arm B (with E8):** reranker trained on the 14 sets plus E8. This is the shifted class prior. Judged by the mixture
  0.16 × class-1 + 0.25 × E10 P050 > 2.24 SE; class-1 pooled loss must be ≤ 0.03.
- **Thresholds:** 2.24 SE (Bonferroni over the two arms). If both arms are met, B is chosen only if B − A on the mixture is > 2.24 SE.
- **Stated in advance:** the expected effect is about +0.001–0.002 on the leaderboard, which is not visible on the public split.

## Stage cv (training sets only, `cv.json`, `cv.log`)
| Arm | Variant | L2 | CV c1 (sub006) | CV c2 (sub006) | CV mixture gap |
|---|---|---|---|---|---|
| A | V3_deep (V1 0.3492, V2 0.3488 at best L2) | 1000 | 0.8580 (0.8606) | 0.3495 (0.3408) | +0.0018 |
| B | V3_deep | 1 | 0.8465 (0.8606) | 0.3422 (0.3266) | +0.0017 |

All variants qualify for A. The class-2 sub006 baselines differ between arms because B's class 2 includes E8.

## Stage eval (`results.json`, `per_molecule.csv`, `eval.log`)
The first attempt crashed before any E10 score was computed: Windows worker processes could not import helpers taken from exp25.
Its logs are kept as `eval_attempt1_pickle_error.*`. The helpers were moved into this script, with no change to any rule or setting,
and the evaluation was rerun. The sub006 baseline is identical to the deployed sub006 on every evaluation set. E10 leakage: 0.

Each cell is gain over sub006 ± SE (z). SEs are paired and clustered by molecule.

| Set | n | sub006 | Arm A (V3, no E8, L2 1000) | Arm B (V3, with E8, L2 1) |
|---|---|---|---|---|
| **E10 P050** | 2000 | 0.4939 | **+0.0220 ± 0.0031 (z 7.19)** | +0.0252 ± 0.0039 (z 6.54) |
| E10 P070 | 2000 | 0.5045 | +0.0207 ± 0.0029 | +0.0301 ± 0.0039 |
| E10 np05 (descriptive) | 690 | 0.4614 | +0.0148 ± 0.0049 | +0.0110 ± 0.0061 |
| E9 | 300 | 0.8478 | −0.0062 ± 0.0060 | −0.0283 ± 0.0086 |
| np_class1 | 250 | 0.8553 | −0.0093 ± 0.0090 | −0.0379 ± 0.0133 |
| e180_class1 | 500 | 0.9075 | +0.0164 ± 0.0044 | +0.0169 ± 0.0046 |
| class 1 pooled | 1050 | 0.8780 | +0.0038 ± 0.0035 | −0.0091 ± 0.0046 |
| mixture 0.16/0.25 | | | +0.0061 ± 0.0010 | +0.0048 ± 0.0012 |

## Decision
- **A met:** E10 P050 z 7.19 > 2.24. The E10 P070 guard is a gain. Class-1 losses are E9 0.0062 and np_class1 0.0093, both ≤ 0.01
  (np_class1 is close to the limit). e180 is a gain.
- **B met.**
- **Both met, so the B − A mixture difference decides:** −0.0013 ± 0.0008, not > 2.24 SE in B's favour.
- **Chosen: arm A** (V3_deep fingerprint model, reranker without E8, L2 1000) → one submission candidate. It is deployed as exp24
  was; upload and submission need the user's approval.

## Notes (not decisive)
- **The E10 gain (+0.022) is larger than the CV expectation (+0.009 on the earlier class-2 sets).** E10 is easier for sub006 (0.494 vs
  0.27–0.37) and less NP-like (NP ≥ 0). The NP ≥ 0.5 subset gains less (+0.015), so the hidden NP-like test may see less than E10.
- **np_class1 (timsTOF, the most test-like class-1 set) loses 0.009 ± 0.009,** just inside the guard.
- **Mixture estimate for A: +0.006 ± 0.001** under the assumed shares; detectability on the public leaderboard is marginal.

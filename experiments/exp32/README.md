# exp32: fixed sub009/sub010 score fusion, judged on E11 (designed, not run)

Pre-registration: `config.json` (sha256 `25fea768347d54ec22af482983afe9973bbdaf7f355929f9dfe86bfe3b71a96f`), written 2026-12-07 before anything was computed.

## Question
- **Replication (reported, no decision):** does exp29's gain of sub010 over sub009 (E10 P050 +0.031) appear on fresh molecules?
  The public leaderboard went the other way (0.287 vs 0.305, about 1 SD).
- **Test (decides):** does an equal-weight fusion of the two rankers beat sub010 on E11?
  - Fusion: per query, the mean of the two systems' within-query z-scored scores. It has no free parameter.

## Data
- **E11:** the last 304 fresh family-disjoint COCONUT molecules (2,496 queries). This is their first use for ranking; exp31 looked
  at their answers only for reachability.
- **Systems:** sub009 and sub010 are rebuilt as sub009b / sub010b from exp31's V3b / C1b, which were trained with E11 blocked.

## Stages
- **S1:** score E11 P050 / P070.
- **S2:** features.
- **S3:** fit sub009b / sub010b at L2 1000 on exp29's 14 training sets.
- **S4:** one evaluation.
- **S5:** only if the rule is met, deploy sub011 (a fusion of the deployed sub009 + sub010).

Everything runs locally; no Rachel training is needed.

## Decision rule
fusion_b vs sub010b:
1. E11_P050 gain > 2 SE.
2. Loss ≤ 0.01 on E11_P070.
3. Loss ≤ 0.01 on each of E9, np_class1 and e180_class1.

**If met:** the final pair becomes sub011 + sub009. **If not:** it stays sub010 + sub009 and development closes.

## Stated in advance
Power is low: the fusion must gain about +0.010–0.016 to pass, and E10 and CV both favour sub010, so a null is the expected result.

**Cutoffs:** S4 by 11 Dec, S5 verified by 13 Dec.

## Result (2026-12-07): rule not met → null
Run: `run.py` stages score / features / cv / eval (logs `*.log`; `results.json`, `per_molecule.csv`, `model_sub00{9,10}b.json`).
- **S1:** E11_P050 / P070 scored, 304 molecules each; excluded keys 1,333 / 429; 0 excluded keys in neighbours or training candidates.
- **S2:** the feature code run with the original V3 + C1 reproduces exp29's E9 features exactly (max diff 0; `feature_check.json`).
- **S3 CV** (reported): class 1 / class 2 MRR: sub009b 0.8579 / 0.3491, sub010b 0.8661 / 0.3629, fusion_b 0.8642 / 0.3619
  (exp29: sub009 0.8580 / 0.3493, exp29 0.8655 / 0.3624).
- **S4:** the first attempt stopped before any rank was computed (multiprocessing could not pickle exp29's helper, as in exp26; logs
  kept as `eval_attempt1_pickle_error.*`). The helpers were moved into `run.py`, and the evaluation was then run once.

Paired SEs are clustered by molecule.

| Set | n | sub009b | sub010b | fusion_b | fusion − sub010b (z) | sub010b − sub009b (z) |
|---|---|---|---|---|---|---|
| **E11_P050** | 304 | 0.5543 | 0.5676 | 0.5766 | **+0.0090 ± 0.0085 (1.05)** | +0.0133 ± 0.0135 (0.98) |
| E11_P070 | 304 | 0.5599 | 0.5734 | 0.5800 | +0.0067 ± 0.0083 | +0.0135 ± 0.0132 |
| E11_np05 | 125 | 0.4992 | 0.5000 | 0.5130 | +0.0131 ± 0.0148 | +0.0008 ± 0.0250 |
| E9 | 300 | 0.8365 | 0.8451 | 0.8453 | +0.0002 ± 0.0044 | +0.0086 ± 0.0071 |
| np_class1 | 250 | 0.8440 | 0.8578 | 0.8665 | +0.0087 ± 0.0079 | +0.0138 ± 0.0109 |
| e180_class1 | 500 | 0.9286 | 0.9207 | 0.9226 | +0.0020 ± 0.0033 | −0.0080 ± 0.0051 |
| E10_P050 (3rd use) | 2000 | 0.5174 | 0.5465 | 0.5453 | −0.0012 ± 0.0037 | +0.0291 ± 0.0056 (5.2) |

**Decision (pre-registered): null.**
- Rule (1) failed: the gain on E11_P050 is z 1.05, below the 2 SE bar.
- Guards (2) and (3) held.
- No sub011. The final pair stays **sub010 + sub009**.

**Replication read** (no decision attached): sub010b beats sub009b on E11_P050 by +0.013 ± 0.014.
- The direction replicates. The size is less than half of E10's +0.031, but the difference is within about 1.3 SE.
- The b-systems reproduce exp29's E10 result (+0.029 vs +0.031), so the smaller E11 gain is not a pipeline difference.
- On NP-like E11 molecules (np05) there is no gain (+0.001 ± 0.025), unlike E10 np05 (+0.036).

**Reading:** the fusion's E11 point estimate is positive and no guard loses, but the test cannot tell it from noise, as the design
anticipated. Development closes.

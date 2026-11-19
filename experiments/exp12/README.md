# exp12: prototype — single-edit candidate generation from spectral neighbours, on top of sub002

**Status: done and audited. The pre-registered decision rule is met at μ_g = 1.0: objective +0.048 (paired SE 0.009), np_class3
+0.113 (SE 0.018), np_class1 −0.017, np_class2 −0.017 (limits 0.03). Validation only — no submission built, no leaderboard claim.
Caveats: μ_g = 1.0 is the grid edge; the GNPS-heavy check set rare_np_class2 loses 0.043; np_class3 is a simulated class 3.**

- Design (pre-registered): `config.json`. Code: `src/casmi/generate.py` (26 reaction rules; `tests/test_generate.py`), `run.py`.
  Added after the first results, evaluation only: `audit.py` and `run.py --official` (official scorer).
- Runtime: first run 880 s, then a crash in a log line (a "Δ" the Windows console couldn't encode) after all caches were written;
  fixed and rerun from caches. The `--official` rerun reproduced the grid and decision exactly. Peak 2.5 GB.
- Regression: re-scored sets reproduce exp10's sub002 rankings exactly (all 5); μ_g = 0 is exactly sub002 (no generated candidates at all).

## New test-domain class-3 set: np_class3
np_class2's 250 Enveda natural products and queries, with the answer also removed from COCONUT (254 COCONUT candidates removed;
241 molecules had their answer there). Baseline MRR is exactly 0 under the official scorer, so no path to the answer remains except generation.

## Generation
11,483 distinct neighbour structures → 202,753 single-edit products (median 12 per neighbour) → only **2,425** within 10 ppm of a query
(1,770 distinct). Most queries get no generated candidate (median 0); the mass filter is strong.

| Set | Answer generated (reachability) |
|---|---:|
| **np_class3** | **44 / 250 (17.6%)** |
| C3 (exp11, GNPS-heavy) | 38 / 226 (16.8%) |

Hits by rule (np_class3): de-hexosylation 9, de-pentosylation 6, O-methylation 5, O-deacetylation 4, aliphatic dehydroxylation 4,
O-hexosylation 3, dehydration 3, others ≤ 2. When generated, the answer ranks well: 21 at rank 1, 41 in the top 5, all 44 in the top 25.

## Results (MRR@25; official scorer = key-based on every set for μ_g = 0 and 1.0)

| μ_g | np_class1 | np_class2 | **np_class3** | e180 (check) | rare_np_class2 (check) | C3 (check) | Objective 0.2/0.3/0.5 | Δ ± paired SE |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (sub002) | 0.830 | 0.448 | 0.000 | 0.891 | 0.399 | 0.000 | 0.3004 | — |
| 0.4 | 0.830 | 0.448 | 0.017 | 0.891 | 0.399 | 0.081 | 0.3087 | +0.008 ± 0.003 |
| 0.6 | 0.830 | 0.447 | 0.032 | 0.891 | 0.399 | 0.114 | 0.3157 | +0.015 ± 0.004 |
| 0.8 | 0.827 | 0.447 | 0.056 | 0.889 | 0.393 | 0.138 | 0.3274 | +0.027 ± 0.006 |
| **1.0 (selected)** | **0.813** | **0.431** | **0.113** | 0.881 | **0.356** | 0.145 | **0.3483** | **+0.048 ± 0.009** |

Paired SE: np_class1/2/3 share the same 250 molecules, so the objective difference is computed per molecule and its SE taken directly.

## Decision (pre-registered)
| Criterion | Value | Met |
|---|---|---|
| Objective gain > 2 paired SE | +0.048 > 0.018 | yes |
| np_class3 gain > 2 SE | +0.113 > 0.036 | yes |
| np_class1 / np_class2 cost ≤ 0.03 | 0.017 / 0.017 | yes |

## Caveats (stated, not fixed after the fact)
1. **Grid edge.** μ_g = 1.0 is the largest value tested and the objective is still rising, while class-2 costs grow fastest at the top
   (rare_np_class2 −0.006 at 0.8, −0.043 at 1.0). Larger μ_g was not tested and should not be chosen without a new pre-registered run.
2. **Crowding-out.** Generated products are, by construction, close to the top neighbours, so analog transfer scores them high. That is
   why hits rank so well and also why they push correct COCONUT answers down: rare_np_class2 66 worse / 0 better (27 lose rank 1);
   np_class2 16 / 0; np_class1 13 / 0. exp10 showed such class-2 costs are real on the leaderboard.
3. **np_class3 is simulated.** It removes a *known* compound from the databases; its spectral neighbours are relatives of a well-studied
   compound. Genuinely novel test molecules may have fewer close relatives, so 17.6% reachability is an upper-side estimate.
4. **Rough leaderboard expectation** (not a claim): unreached share 0.43–0.60 × 0.113 ≈ +0.05 to +0.07, minus class-1 share × 0.017
   and COCONUT class-2 share × 0.017–0.043 ≈ −0.007 to −0.018 → **about +0.03 to +0.06 if np_class3 is representative**, and ≈ 0 or
   negative if it is not (the exp10 pattern).
5. **Deployment.** Generation needs RDKit. It can be avoided by precomputing the single-edit products (and fingerprints) of all
   ~274k training structures offline (the 11,483 neighbours took ~90 s, so roughly an hour), which keeps inference numpy + pyarrow only.

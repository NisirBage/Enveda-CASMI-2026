# exp20: PubChem (NP ≥ 1) candidates + retrained pairwise reranker, against sub006

**Status: done. Pre-registered decision rule NOT MET** — by a narrow margin on the COCONUT cost criterion. The PubChem-only gain is
large (E5 P050 +0.249 ± 0.022), class-1 guards pass, but the loss on fresh COCONUT-reachable class 2 at P050 is 0.01025 against a limit
of 0.01. Validation only — no submission built.

- Pre-registration `config.json` sha256 `1003f44c7671a955cb7b25c438391c2d777c33a28273cc38a8b66e2973d0aba4`, written 2026-12-01 12:30 (+05:30)
  before any scoring and unchanged. Not committed before the run; the hash and timestamps are the integrity evidence.
- Code: `run.py`; `src/casmi/rerank_features.py` (new `FEATURES_PC`, `pubchem_rows`, `combine_pc`; `PairwiseLogistic` takes an optional
  feature list — exp18 behaviour unchanged); test `tests/test_rerank_features.py::test_pubchem_rows_and_combine` (59 tests pass).
- Outputs: `sets.json`, `cv.json`, `model.json`, `results.json`, `per_molecule.csv`, `run.log`.
- Runtime: the first attempt was stopped by a session end during E7 scoring (`run_attempt1_interrupted.log`); the rerun reused the six
  hash-guarded scored caches and reproduced identical sets. Rerun wall time 44,482 s, of which ~10 h was the machine idle/asleep overnight
  (gap between 3,106 s and 40,188 s in `run.log`); peak 3.4 GB, 4 workers.

## Integrity
- PubChem NP ≥ 1 subset: 2,319,979 rows of the sub003 asset (`data/processed/exp20/pubchem_np1.parquet`, same columns and order).
- New sets (hash-sampled, all full size): E5 300 PubChem-only (978 spectra), E6 300 COCONUT (2,537), E7 300 class 1 (1,716), TRPa 600
  PubChem-only at P050 (2,982), TRPb 600 at P070 (2,686). E5–E7 are family-disjoint from every earlier answer (T, G1, E1, E2, E3, E4,
  TR2a, TR2b, TR1; 23,794 blocked keys); TRPa/TRPb are family-disjoint from E5–E7 (4,713 blocked keys). All E5/TRP molecules are
  PubChem-only, all E6 in COCONUT, sets pairwise disjoint.
- Only 432 PubChem-only molecules were family-disjoint from earlier sets, so E5 is 300 of those 432; E5 queries have larger PubChem windows
  (323 PubChem candidates per query) than TRPa/TRPb (127/132).
- Masked references: 0 excluded keys among neighbours or training candidates for all six masked sets.
- The sub006 baseline built from this run's features equals the deployed `casmi.learnrank.rerank_model` on all 7 evaluation sets.
- PubChem fragments: 692,029 structures fragmented with the unchanged `fragment_masses` (int32 ×1e5 encoding, round trip asserted).
- Training: 5,400 queries (1,500 class 1, 2,700 COCONUT class 2, 1,200 PubChem-only), 5,249 with the answer in the pool.

## Selection (5-fold CV grouped by molecule)
| L2 | CV c1 | CV c2 COCONUT | CV c2 PubChem-only | CV c2 pooled |
|---:|---:|---:|---:|---:|
| 1 | 0.8576 | 0.3452 | 0.2649 | 0.3205 |
| 10 | 0.8578 | 0.3452 | 0.2650 | 0.3205 |
| 100 | 0.8572 | 0.3453 | 0.2645 | 0.3204 |
| **1000 (selected)** | 0.8537 | 0.3480 | 0.2623 | **0.3216** |
| sub006 on the same queries | 0.8564 | 0.3479 | 0 | 0.2408 |

All strengths pass both CV guards. The sub006 reference is partly in-sample (exp18 was trained on many of these queries), so the CV
comparison favours it. Final weights (standardized): base +0.87, is_coconut −0.29, abs_ppm −1.32, f_sqrt +0.33, f_count −0.12, f_int +0.60,
f_noshift +0.29, f_top5 +0.31, log_nfrag −0.84, pct_base +0.27, pct_fsqrt +0.30, **is_pubchem −1.80**.

## Fresh evaluation (official-key matching; Δ = model − sub006 ± paired SE)
| Set | sub006 | model | Δ | better / worse | rank 1 | answer in pool | PubChem in top 25 |
|---|---:|---:|---|---|---|---:|---:|
| **E5 P050 (primary)** | 0.011 | 0.260 | **+0.249 ± 0.022** | 155 / 2 | 3 → 57 | 296 | 8.0 |
| E5 P070 | 0.011 | 0.269 | +0.258 ± 0.022 | 163 / 1 | 3 → 59 | 296 | 8.2 |
| **E6 P050 (COCONUT)** | 0.303 | 0.293 | **−0.0103 ± 0.0097** | 55 / 84 | 53 → 53 | 284 | 4.2 |
| E6 P070 | 0.327 | 0.320 | −0.007 ± 0.010 | 52 / 80 | 58 → 58 | 284 | 4.2 |
| E7 (class 1) | 0.886 | 0.883 | −0.003 ± 0.004 | 4 / 9 | 261 → 260 | 295 | 3.8 |
| np_class1 (timsTOF guard) | 0.855 | 0.854 | −0.001 ± 0.007 | 9 / 21 | 195 → 195 | 250 | 5.0 |
| e180_class1 (timsTOF guard) | 0.907 | 0.907 | −0.001 ± 0.004 | 9 / 11 | 426 → 425 | 500 | 1.1 |

sub006's non-zero E5 score (0.011) comes from a few answers that match COCONUT or training candidates under the official (tautomer) key.

## Decision (pre-registered)
| Criterion | Value | Met |
|---|---|---|
| E5 P050 gain > 2 paired SE | +0.249 > 0.045 (11 SE) | yes |
| loss ≤ 0.01 on E6 P050 and E6 P070 | 0.01025 and 0.0068 | **no** (P050 exceeds by 0.0003) |
| loss ≤ 0.01 on E7 / np_class1 / e180_class1 | 0.0033 / 0.0011 / 0.0006 | yes |

**Rule not met.** The E6 P050 loss is itself not significant (1.06 SE), and the miss is far smaller than its uncertainty, but the rule
was fixed in advance and is applied as written. Relaxing the threshold after seeing the result would not be a pre-registered decision.

## Descriptive (not decisive)
Mixture with the exp15 post-hoc shares (class 1 0.16, COCONUT class 2 0.25, rest unreached) plus a PubChem-only share s:
predicted public-score change −0.003 (s = 0), +0.010 (s = 0.05), +0.022 (s = 0.10). Single-submission noise is ≈ 0.015–0.02, so only a
PubChem-only share of roughly 10% or more would be visible on the leaderboard. sub003's result (0.225 vs 0.237) suggested the share is
small or hard to reach. The two are not directly comparable: sub003's within-pool MRR on pc_gap was 0.28–0.36 (exp10, unmasked, 63%
GNPS), similar to this model's 0.26 on E5 at P050 (296/300 in pool); the difference here is mainly the lower cost on other classes, not a
better PubChem-only ranking.

## Interpretation
- Established on fresh family-disjoint public-library data: with fragment features and a learned PubChem prior, PubChem-only class-2
  answers become reachable (0.011 → 0.260 at P050; 57 rank-1 hits vs 3), at a cost of about 0.003–0.010 on COCONUT-reachable class 2 and
  class 1 — roughly a third of sub003's cost profile (exp10: −0.019 / −0.021).
- The model controls crowding with a strong PubChem penalty (−1.80) — PubChem candidates are only about 4 of the top 25 on COCONUT and
  class-1 queries.
- Not established: any leaderboard effect; behaviour on timsTOF PubChem-only molecules (none available locally).

## Options (need the user's decision; nothing started)
1. Stop here: sub006 stays primary.
2. A new pre-registered variant aimed at the COCONUT cost (e.g. a PubChem-specific base-score interaction, or a cap on PubChem entries),
   evaluated on **new** fresh sets — E5/E6/E7 have now been seen and cannot serve as fresh evidence for a revised model.
3. Use one spare submission slot as an explicitly exploratory *probe* of the hidden PubChem-only share (not adopted, not a final-selection
   candidate unless the leaderboard and a pre-specified threshold say so). This changes the protocol and is the user's call.

## Outcome of the probe (option 3, chosen by the user)
The probe was deployed as sub007 (experiments/exp21) and submitted once. **Public LB 0.284 against sub006's 0.285 (Δ −0.001).** Under
`PROBE_PROTOCOL.md` this is the middle row: not distinguishable from sub006, so the final selection is sub006 + sub007. The implied
PubChem-only share is ≈ 0.01 ± 0.07. This does not change the verdict above: the decision rule was not met.


# exp16: fragmentation-score reranking of database candidates at low structural proximity

**Status: done. Pre-registered decision rule NOT met.** The rule selected on the tuning set (RANK_0.5) improves the primary set
(population A, P050: +0.064 ± 0.017) and P070 (+0.031), but costs class 1 heavily (np_class1 −0.248, e180_class1 −0.074; limit 0.01).
No submission. The fragmentation signal itself is real; see "Observations after the decision" for what this does and does not justify.

- Pre-registration `config.json` sha256 `aaf5992f…` (unchanged). Code: `src/casmi/fragments.py` (fragmentation + explanation score),
  `run.py`. Outputs: `results.json`, `per_molecule.csv`, `tuning_set.json`, `run.log`. Runtime 1,426 s (4 workers), peak 2.9 GB.

## Integrity
- R0 reproduces `pipeline2.merge` (sub002) exactly on all 7 sets.
- Tuning set T: 300 NP-like public-library molecules (eligible pool 9,720; 2,906 non-timsTOF query spectra), disjoint from every
  splits_v5 query set and both exp15 populations; P050 mask removed 12,831 keys (sha256 `4274a7ee…`); nearest remaining relative
  max 0.496; no excluded key among neighbours or training candidates.
- Evaluation sets are exp15's cached, invariant-checked references (population A P050 / P070 / P100, population B P050) and the exp12
  caches for the class-1 guards. Fragments: 114,156 candidate structures, none empty (median 77 fragments).

## Results (MRR@25; Δ vs R0 ± paired SE; rank-1 count)

| Set | R0 (sub002) | RANK_0.25 | **RANK_0.5 (selected)** | RANK_0.75 | LIN_0.5 | LIN_1.0 | LIN_2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **T_P050 (tuning)** | 0.252 | 0.295 | **0.296** | 0.272 | 0.289 | 0.281 | 0.274 |
| A_P050 (primary) | 0.268 | 0.338 | **0.332** (+0.064 ± 0.017) | 0.316 | 0.338 (+0.071 ± 0.015) | 0.330 | 0.318 |
| A_P070 | 0.370 | 0.361 | **0.401** (+0.031 ± 0.020) | 0.398 | 0.409 (+0.039 ± 0.014) | 0.392 | 0.356 |
| A_P100 | 0.448 | 0.364 | **0.423** (−0.025 ± 0.020) | 0.455 | 0.475 (+0.027 ± 0.012) | 0.462 | 0.402 |
| np_class1 (guard) | 0.830 | 0.452 | **0.582** (−0.248 ± 0.025) | 0.690 | 0.823 (−0.007 ± 0.007) | 0.785 | 0.677 |
| e180_class1 (guard) | 0.891 | 0.773 | **0.816** (−0.074 ± 0.012) | 0.862 | 0.904 (+0.013 ± 0.004) | 0.901 | 0.888 |
| B_P050 (report only) | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |

Rank-1 counts on A_P050: R0 38, RANK_0.5 48, LIN_0.5 52 (of 250).

## Pre-registered decision (selected rule RANK_0.5)
| Criterion | Value | Met |
|---|---|---|
| A_P050 gain > 2 paired SE | +0.064 > 0.034 | yes |
| A_P070 gain ≥ 0 | +0.031 | yes |
| np_class1 and e180_class1 each lose ≤ 0.01 | −0.248 / −0.074 | **no** |

**Not met.** Nothing is adopted.

## Why the selected rule failed
The rank-blend rules replace sub002's scores by within-molecule rank percentiles. For class 1, sub002's top training candidate
usually wins by a wide margin (exact spectral match, s1 high); a percentile keeps only its order, so a modest fragment-score
advantage of another candidate can overturn it. The tuning set contained only class-2 queries, so the selection objective could not
see this cost. That is a design flaw of this pre-registration: **the tuning objective had no class-1 guard.**

## Observations after the decision (post hoc; not used to adopt anything)
- Every non-baseline rule improves A_P050 (+0.05 to +0.07): a neighbour-independent fragmentation signal does help rank database
  candidates when no close relative exists. The tuning set agreed in direction (+0.02 to +0.04).
- LIN_0.5 would have met all three criteria (A_P050 +0.071 ± 0.015, A_P070 +0.039, np_class1 −0.007, e180_class1 +0.013) and also
  improves A_P100 (+0.027). It was second on the tuning set (0.289 vs 0.296). **Choosing it now would be selection after seeing the
  evaluation and guard results**, so this run cannot support adopting it; the evaluation sets used here are no longer clean for it.
- Population B is unaffected (its answers are almost never in COCONUT, so reranking COCONUT cannot reach them).

## What a valid next step would need (for review; nothing started)
A new pre-registration that fixes the flaw, not the result:
1. The selection objective includes a class-1 guard on its own tuning data (class-1 queries disjoint from np_class1 / e180_class1),
   e.g. maximise tuning class-2 MRR subject to tuning class-1 loss ≤ 0.01.
2. Fresh evaluation molecules not used in exp15 / exp16 for the class-2 decision. The 250 Enveda NP examples have now been seen by
   these rules; a fresh test-domain timsTOF NP set does not exist in the data, so the confirmatory evidence would be a new
   non-timsTOF NP P050 set plus, if adopted, one leaderboard submission as a single pre-specified test (not a selection).
3. Deployment needs fragment masses precomputed offline for every structure that can be a candidate (COCONUT + training).

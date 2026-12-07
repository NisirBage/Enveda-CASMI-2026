# exp31: coverage for out-of-library (class-3) molecules — designed, not run

**Status:** pre-registered on 2026-12-07 (`config.json`, sha256 `9c1c275b13a07ce4…`). Nothing has been built or computed. Stage S0 (a Kaggle
notebook push) and stage S1 (Rachel GPU retraining) each need the user's approval.

## Why
- On E10, whose answers are in COCONUT by construction, exp29 reaches MRR 0.547 and misses 9.9% of answers. The public LB is 0.287.
- The LB readings put 40–60% of public molecules out of reach of database retrieval. The PubChem-only share is near 0 (sub007).
- More ranking work cannot reach those molecules. Coverage is the only lever left with a plausible size.
- Precedent: exp12 (single edits of spectral training neighbours) reached simulated class 3. That did not show on the LB (sub004).
  exp15 explained it: the gain vanished once close training relatives were removed.

## What is new
Seeds for the edits come from **COCONUT as well as training structures**, retrieved by the **exp29 embedding**. exp12 could seed only
from training structures, because only they have spectra to compare. The question is whether such seeds are one edit away from class-3
answers that have no close training relative.

## Stages
| Stage | What | Stop condition |
|---|---|---|
| S0 | Check RDKit on Kaggle (one-cell private notebook) | No RDKit and no approved wheel |
| S1 | Retrain V3 and C1 on Rachel with the 304 molecules blocked (they were in training); retrain the 16-feature reranker → sub010b | Check fails |
| S2 | Build E11 from the 304: answer removed; strata Q100 / **Q070** / Q050 by nearest remaining COCONUT relative | — |
| S3 | Reachability only: is the answer among ≤ 100 generated products per query? | **< 8% on E11_Q070 → null** |
| S4 | Score products with sub010b's model minus μ; μ chosen on class-1 and E10 cost guards only | No qualifying μ |

**Decision rule:** E11_Q070 gain over sub010b > 3 clustered SE. Loss ≤ 0.01 on E9, np_class1, e180_class1 and E10_P050. The
leaderboard is not used.

## What to expect
- **Public LB:** if it works, about +0.00 to +0.015, which the public LB cannot resolve. Any benefit would be expected on the private
  split only.
- **Power:** 304 molecules is enough only if reached answers rank well (mean RR around 0.25).
- **Timeline:** S0 under an hour; S1 about a day on Rachel; S2–S3 about a day; S4 1–2 days; deployment 1–2 days.
  - Cutoffs: if S3 has no result by 10 Dec, or S4 by 12 Dec, the experiment is reported incomplete and the final pair stays
    sub010 + sub009.
- **Risk:** this is the third coverage attempt. Two earlier ones (PubChem, exp12 generation) did not transfer.

## S0 result (2026-12-07)
RDKit is absent from Kaggle's image. RDKit 2026.03.3 from an attached wheel (private dataset `casmi26-rdkit-wheel`) installs offline and
gives results identical to the local run. See `S0_RESULT.md`.

## S1 result (2026-12-07)
- `s1_build.py`: E11 rebuilt with exp28's rules: 304 molecules (identical count), 2,496 query spectra (≤ 16 per molecule), 125 with
  NP ≥ 0.5. E11 families (answers + Tanimoto ≥ 0.5 relatives): 1,333 keys; block 31,956 → 32,725 keys. Training spectra 1,725,902 →
  1,718,601. Leak check: 0 E11 query rows and 0 E11 answers in the training or monitor rows (`data/processed/exp31/s1_summary.json`).
- Rachel (`hpc/rachel.ps1 exp31`, log `hpc/rachel_exp31.out`):
  - **V3b** (exp25 V3_deep spec, `hpc/configs/exp31_V3b.json`): job 31598, 30 epochs at about 42 s, selected epoch 29, monitor BCE
    0.06500 (exp25 V3_deep 0.06496); sha256 `c507243e7144…`.
  - **C1b** (exp29 C1 spec initialised from V3b, `hpc/configs/exp31_C1b.json`): job 31599, selected epoch 1 (as exp29), numpy-vs-torch
    max difference 9.7e-8; sha256 `bda7a4ac62fb…`.
- `s23.py --stage sets`: strata (`strata.json`). After removing only the answer, 41% of E11 molecules keep a relative ≥ 0.7 in the pool
  and 84% one ≥ 0.5. Mean structures removed: Q100 1.1, Q070 3.6, Q050 15.8.
- Not done: the exp12-style seed comparison (spectral training neighbours) listed as reported-only in S3.

## S3 result (2026-12-07): gate not met → exp31 null
`s23.py --stage reach` (`reach.json`, `reach_per_molecule.csv`, `reach.log`). 13,601 unique seeds, 261,517 edit products, only **284**
of them within 10 ppm of a query's neutral mass (median kept products per query: 0).

| Stratum | Reached | Share |
|---|---|---|
| E11_Q100 | 5 / 304 | 1.6% |
| **E11_Q070 (gate)** | **4 / 304** | **1.3%** (threshold 8%) |
| E11_Q050 | 3 / 304 | 1.0% |

**Decision (pre-registered): null.** No ranking is evaluated (S4 not run), no sub011. Final pair stays **sub010 + sub009**.

**Post-hoc diagnostic** (`posthoc_upper_bound.py/.json`; written after the gate failed and decides nothing): an answer is one listed edit
away from *some* remaining pool structure for 29.3% (Q100), **18.1% (Q070)** and 6.6% (Q050) of E11. So the rule set itself could
have passed the gate at Q070; the failure is in seed retrieval. The top 50 structures by embedding cosine within ±250 Da almost never
include the one-edit parent, because an edit fixes the mass difference exactly and the cosine ranking ignores it. A mass-conditioned
retrieval (for each rule's mass delta, the top structures at exactly query mass − delta) would address this. Its upper bound, 18% at Q070
falling to 6.6% at Q050, was measured on E11's answers. Any test of it on E11 would be a second, informed look. No fresh family-disjoint
molecules remain to test it cleanly.

## Closed (2026-12-07)
exp31 is closed as null. The mass-conditioned seed retrieval suggested by the post-hoc diagnostic was **not** run: it could only be
measured on E11 as an informed second look, and its expected public gain is below what the leaderboard can resolve. No sub011 exists.
The final pair stays **sub010 (primary) + sub009 (second)**, as pre-registered in `experiments/exp29/config.json`.

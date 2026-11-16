# M3 — Validation splits and query sets (splits_v1)

Built by `scripts/build_splits.py --version v1` (seed 20261116, 225 s). Loaded through `casmi.splits.load_query_set()`.
Leakage is tested in `tests/test_splits.py` (6 tests pass). A rebuild from scratch reproduced byte-identical outputs. Files are in `data/processed/splits_v1/` (not in git, deterministic to rebuild).
Hashes of inputs and outputs are in `manifest.json`.

## Principles

- **Identity:** `scoring_ik14`, the official metric canonicalization under RDKit 2026.03.3. Never the supplied `inchikey14`.
- **Unit:** the molecule. Folds come from a salted SHA-1 of the key, so assignment doesn't depend on row order.
- **Queries look like the test set:** timsTOF spectra, one of the 10 test adducts, mass 157–1,159 Da, at most 16 spectra per molecule.
- **Reference rule:** each query set lists exclusions (rows or whole molecules). Every experiment must take its searchable library and
  training data from `QuerySet.reference_mask()`, never from its own filtering.

## Folds (`molecule_folds.parquet`)

| Protocol | Group key | Notes |
|---|---|---|
| P1 molecule-disjoint | scoring_ik14 | 5 folds |
| P2 scaffold-disjoint | Murcko scaffold | 5 folds. 139,749 groups. The 13,874 acyclic molecules each form their own group, so they don't collapse into one giant group. Generic scaffold is stored for a stricter variant. |

The table also stores the RDKit NP-likeness score (Ertl), mass and flags for every molecule.

## Query sets

| Set | Molecules | Spectra | What is removed from the reference | Stands in for |
|---|---:|---:|---|---|
| `np_class1` | 250 | 1,183 | Only the enveda-np-examples spectra. Every molecule keeps its spectra from other libraries. None of them have other timsTOF spectra. | **Class 1**: same molecule, but only cross-instrument public spectra |
| `p1_random` | 500 | 2,304 | Query molecules | Class 2/3 in drug-like (enveda-180) chemistry |
| `p1_nplike` | 500 | 2,237 | Query molecules | Same, restricted to the top quartile of NP-likeness |
| `p2_nplike` | 500 | 2,232 | All 4,555 molecules sharing a query scaffold | Harder structural generalisation (class 3-like) |

There's a median of 4 query spectra per molecule in every set (the test median is 3).

## Caveats (important for interpreting scores)

1. **The "NP-like" sets aren't natural-product chemistry.** Median NP-likeness is −0.76 for p1_nplike and −0.77 for p2_nplike.
   For np_class1 it's **+1.42**. The top quartile of enveda-180 is still drug-like. Only `np_class1` is in the test's chemical domain,
   and it has just 250 molecules, so the standard error of its MRR is about ±0.02–0.03.
2. **Adduct coverage differs:** np_class1 contains all 10 test adducts, including water losses. The p* sets have almost none,
   because enveda-180 has almost no water-loss spectra.
3. **The class mix of the hidden test set is unknown.** A competitive system must do well on np_class1 (retrieval) *and* on the
   novel sets (candidate generation from structure databases). Optimising one number would be misleading.
4. **Overfitting risk:** these 1,750 query molecules are the development set. Before a final model is selected, a second,
   untouched set (P1/P2 fold 1) should be held out for confirmation.
5. **For class 2 evaluation, novel-set molecules are absent from train-only candidate pools by construction.** Their MRR measures
   the candidate generation stage (e.g. an external DB) as much as the ranking.

## Metrics to report for every experiment (per query set)

MRR@25 (official), recall@1/5/25 and at the candidate-pool cut-off, candidate pool size, and breakdowns by ion mode, adduct,
mass bin and number of query spectra.

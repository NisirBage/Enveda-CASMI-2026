# M2 — Molecule-level reference index

Built by `scripts/build_reference_index.py` (4 workers, 2,336 s wall). It reads train.parquet metadata
columns only and never loads the peak arrays.
Input sha256 `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98` (3,033,286,496 B), RDKit 2026.03.3.
The full manifest and statistics are in `data/interim/reference_index_manifest.json`.

## Outputs (data/interim/, not tracked in git; regenerate with the script)

| File | Rows | Key |
|---|---:|---|
| `spectra_meta.parquet` | 2,539,608 | `row_id` (global row index in train.parquet) → lib, adduct, mode, precursor, ppm error, `is_timstof`, **`scoring_ik14`** |
| `structures.parquet` | 277,566 | source SMILES → scoring IK14, heavy-atom composition, exact mass, charge, supplied IDs, canonicalization time |
| `molecules.parquet` | 274,195 | **scoring IK14** → spectrum count, libraries, timsTOF count, adducts, representative SMILES and mass |
| `_canon_cache.parquet` | 277,566 | Canonicalization cache. Lets a rerun skip the ~38 min step. |

## Findings

**Identity**
- There are 0 canonicalization failures. The training set has **274,195 scoring identities**, versus 275,810 supplied `inchikey14` values.
- 4,468 structures (1.6%) get a scoring IK14 that differs from their supplied `inchikey14`.
  1,541 scoring keys merge two or more supplied IK14s. 11 supplied IK14s split into more than one scoring key.
- **Consequence:** splitting on supplied `inchikey14` would leak about 1.5k tautomer-equivalent molecule pairs across folds.
  Splits and candidate dedup **must** use `scoring_ik14`. (The earlier tautomer audit didn't strip stereo first and used RDKit 2026.9.2.
  That's why its 274,377 doesn't match this result.)

**Domain overlap: the key structural fact for validation**
- 183,191 molecules have timsTOF spectra (enveda-180 and enveda-np-examples). Only **2,539** of those also have spectra
  from a non-timsTOF library. 91,004 molecules have non-timsTOF spectra only.
- All 250 `enveda-np-examples` molecules also appear in other libraries. This makes them a near-exact analogue of
  **class 1**: timsTOF queries whose answer exists only as spectra from other instruments.
- enveda-180 molecules rarely appear elsewhere (2,289 of 182,941). Holding one out leaves no copy of it anywhere,
  so it behaves like class 2/3, but in drug-like chemistry.

**Adducts**
- 362,731 training spectra (14%) use adducts that can't appear in the test set. These are still usable as reference spectra, but need a different mass offset.
- The water-loss test adducts are almost absent from timsTOF training data: `[M-H2O+H]+` 24, `[M-2H2O+H]+` 8, `[M-H2O-H]-` 1.
  Across all libraries there are 21,682, 3,439 and 285 respectively. Their precursor-to-neutral-mass mapping must be exact, because those adducts
  can't be learned from timsTOF data.

**Label quality (|precursor_error_ppm|)**
- enveda-180, spectraverse, msdial, masaryk and enveda-np-examples: ≤ 0.2% of spectra exceed 10 ppm.
- **riken 26.5%**, pluskal_ms2 9.6%, gnps 8.3%, massbank 7.9% and mona 6.4% exceed 10 ppm, with p95 values in the hundreds to thousands of ppm.
  These are likely wrong adduct or structure labels, or isotope picks. Reference spectra should be filtered on ppm error,
  and the threshold tested as a parameter.

**Coverage and cost**
- 271,608 of 274,195 molecules (99.1%) fall in the test's mass range of 157–1,159 Da. The median mass is 333 Da (the test median is 348).
- Spectra per molecule: median 6, p90 14, max 1,468. Heavy repeats need per-molecule capping or aggregation in retrieval.
- Canonicalization: median 5.3 ms, p99 763 ms, max 8.6 s per structure. Large structures dominate the cost.
  At inference, candidate keys should be **precomputed offline** for any candidate database, never computed inside the 9 h notebook.

## Implications for M3 (validation design)

1. Group by `scoring_ik14`.
2. Use two query sets that mirror the novelty classes:
   - **V-class1:** enveda-np-examples queries (timsTOF). The reference set keeps the same molecule's spectra from other libraries.
   - **V-novel:** held-out timsTOF molecules removed from the reference set entirely (P1). Add scaffold or cluster holdout (P2) for
     the harder structural-generalisation setting.
3. Report MRR@25 and recall@K per query set, adduct, mode and mass bin. The leaderboard mix of classes is unknown, so no single
   number is the target.

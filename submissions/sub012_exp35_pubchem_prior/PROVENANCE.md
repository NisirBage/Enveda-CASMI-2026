# sub012_exp35_pubchem_prior — provenance

- **`submission.csv`** (sha256 `403acc2d83e5e57ec6f287ebd44f8f0235b8ea8dca64d48996eb5c9fa77d6589`):
  - 400 rows and 10,000 guesses: 7,620 training, 2,022 COCONUT and 358 PubChem.
  - 0 fallback rows.
  - 4 within-row duplicate scoring keys (tautomers; allowed).
- **System (exp35):**
  - Candidates: training + COCONUT plus PubChem NP ≥ 1 within 10 ppm (2,319,979 structures; exp20/sub007 table and fragments).
  - Ranking: a 17-feature pairwise logistic model:
    - sub006's 11;
    - 3 from V3c and 2 from C1c (exp35 Rachel retrains with the PubChem-only validation sets blocked);
    - is_pubchem.
  - Then `z(score) + 0.15 · pop`, with PubChem documentation counts for pool and PubChem candidates.
  - Code: `casmi.pcpoprank`. Bundle: `submission_bundle_v12`.
- **External inputs:**
  - The PubChem table and fragments come from the private dataset `casmi26-bundle-v7`.
  - `pool_popularity.csv` comes from the public `dmitriigluzdov/casmi26-pubchem-popularity-prior`.
  - Both are attached, not re-uploaded, and their sha256 is checked at run time.
  - PubChem pop (`pc_pop.npy`, in the bundle) was derived from the same public dataset's `pc_/delta_pc_/growth_pc_` arrays. The download
    was approved by the user on 2026-12-08.
- **Decision:** exp35's pre-registered rule (`experiments/exp35/config.json`, sha256 `c621e48e…`) was **met**, against sub011c:
  - E5 P050 (PubChem-only) +0.268 ± 0.022 (z 12.3);
  - E6 P050 +0.000, E6 P070 +0.005, E11 P050 −0.000;
  - E7 +0.006, np_class1 −0.001, e180_class1 −0.000.
- **Equivalence (exp36):** `experiments/exp36/equivalence.json`. Every reciprocal rank and the MRR equal exp35 on all eight evaluation sets
  (2,554 queries).
- **Offline simulation** (`kaggle_simulation.json`): 493 s, 2.36 GB peak working set, byte-identical output.
  - The inputs mirrored Kaggle's three datasets, including bundle v7's older `casmi` package.
  - RDKit was never loaded; network and subprocess calls were blocked; inputs were unchanged.
  - Local run: 406 s.
- **Compared with sub011 on the local test file:** 398 of 400 rows have the same first guess; no row is fully identical. The local test
  file consists of training examples, so this checks format and behaviour only.
- **Expected public Δ vs sub011:** +0.00 to +0.05, depending on the share of public molecules that are PubChem-only.
- **Final pair (user, 2026-12-09, after the public scores): sub012 + sub009.** Recorded in `experiments/exp35/README.md`.
- **`manifest.json`** records `git_code_dirty: true`: the inference code was uncommitted when it ran.

## Kaggle (2026-12-09; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v12`, 11 files: `casmi.zip` and the 10 bundle assets
  (`data/processed/kaggle_upload_v12/upload_dataset.log`).
- **Notebook:** private `nisirsanangbage/casmi26-exp35-pubchem-prior`, version 1, internet off. Attached: bundle v12, bundle v7, the
  public popularity dataset and the competition data. The checksums of the PubChem table, fragments and popularity file all matched.
  Its log is `kaggle_run_v1.log`.
- **Kaggle output `submission.csv`:** sha256 `403acc2d…`, **byte-identical** to this folder's `submission.csv` and to the offline
  simulation.
- **Submission:** made by the user from the notebook page on 2026-12-09 (scriptVersionId 380029758). **Public LB 0.286**.
  - For comparison: sub011 0.277, sub010 0.287, sub009 0.305.
  - Δ vs sub011 is +0.009, within one public SD; it lies at the low end of the expected +0.00 to +0.05.

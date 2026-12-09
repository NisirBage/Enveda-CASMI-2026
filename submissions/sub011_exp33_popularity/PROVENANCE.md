# sub011_exp33_popularity — provenance

- **`submission.csv`** (sha256 `5690757dd4c78bebde881a82f11f92651cdf0ff907422aa62bd084c3b0c09913`):
  - 400 rows and 10,000 guesses: 7,951 training and 2,049 COCONUT.
  - 0 fallback rows.
  - 4 within-row duplicate scoring keys (tautomers; allowed).
- **System:** sub010 (exp29's 16-feature pairwise logistic ranking), then per query `z(sub010 score) + 0.15 · pop`, where
  `pop = ln(1 + PubChem substance records) + ln(1 + PubMed articles)`.
  - Code: `casmi.poprank`.
  - Bundle: `submission_bundle_v11` = v10 + `sub011_settings.json`.
- **Popularity data:** `pool_popularity.csv` of the public Kaggle dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior` (version 13;
  PubChem data courtesy of the U.S. National Library of Medicine; counts rebuilt by Dmitrii Gluzdov). It is attached to the notebook, not
  re-uploaded, and its sha256 `33955e2f…` is checked at run time.
  - The download was approved by the user on 2026-12-08: `data/external/pubchem_popularity/download_manifest.json`.
  - The formulation and the weight 0.15 come from public notebooks (wangpenghua; dmitriigluzdov).
- **Decision:** exp33's pre-registered rule (`experiments/exp33/config.json`, sha256 `4064c0a4…`) was **met**, against sub010:
  - E10 P050 +0.0709 ± 0.0056 (z 12.6; fourth use of E10, 3 SE bar);
  - E11 P050 (E11-blocked models) +0.077 ± 0.014;
  - np_class1 +0.070; E9 −0.005; e180_class1 −0.008 (guard 0.01).
- **Equivalence (exp34):** `experiments/exp34/equivalence.json`. Every reciprocal rank and the MRR equal exp33 on E10 P050, E10 P070,
  E9, np_class1 and e180_class1 (5,050 queries). The bundle's stored-key map equals the one exp33 used.
- **Offline simulation** (`kaggle_simulation.json`): 269 s, 2.13 GB peak working set, byte-identical output. RDKit was never loaded;
  network and subprocess calls were blocked; inputs were unchanged.
  - Local run: 284 s.
- **Compared with sub010 on the local test file:** 396 of 400 rows have the same first guess, and 5 rows are fully identical. The local
  test file consists of training examples, so this checks format and behaviour only.
- **Expected public Δ vs sub010:** about +0.02 to +0.04. Validation answers are better documented than hidden molecules, and only
  molecules among our candidates can gain.
- **Proposed final pair (pre-registered in exp33):** sub011 (primary) + sub010 (second). **Final choice (user, 2026-12-08, after the public
  scores): sub011 + sub009.** This leaderboard-informed deviation is recorded in `experiments/exp33/README.md`.
- **`manifest.json`** records `git_code_dirty: true`: the inference code was uncommitted when it ran.

## Kaggle (2026-12-08; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v11`, 10 files: `casmi.zip` and the 9 bundle assets
  (`data/processed/kaggle_upload_v11/upload_dataset.log`).
- **Notebook:** private `nisirsanangbage/casmi26-exp33-popularity`, version 1, internet off. Attached: the bundle, the competition data
  and the public `dmitriigluzdov/casmi26-pubchem-popularity-prior`.
  - The run completed in 550 s. The popularity file was found, and its sha256 matched (710,701 keys).
  - Its log is `kaggle_run_v1.log`.
- **Kaggle output `submission.csv`:** sha256 `5690757d…`, **byte-identical** to this folder's `submission.csv` and to the offline
  simulation.
- **Submission:** made by the user from the notebook page on 2026-12-08 (scriptVersionId 379764173). **Public LB 0.277**.
  - For comparison: sub010 0.287, sub009 0.305, sub006 0.285.
  - Δ vs sub010 is −0.010, about −0.5 to −0.7 public paired SD.
  - The expected Δ was +0.02 to +0.04, so the result is about 1.5–3 SD below expectation.

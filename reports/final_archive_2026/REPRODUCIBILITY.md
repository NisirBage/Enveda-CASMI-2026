# Reproducibility guide

Nothing here was executed during the archival task; commands are the ones recorded in the experiment READMEs and scripts.

## Environment (recorded on the development machine)
- Windows 11, Python 3.13.7, packages pinned in `requirements.txt`: rdkit 2026.3.3 (must match the official scorer; `src/casmi/identity.py`
  refuses other versions), numpy 2.5.4, pyarrow 26.0.1, pillow 13.0.0. The virtual environment also had kaggle 2.2.5 and jupytext 1.19.6
  (used only for uploading and notebook conversion).
- Hardware: 7.5 GB RAM (one exp15 run needed `--workers 2`, `OPENBLAS_NUM_THREADS=1` to stay within memory).
- All steps are CPU-only. No step needs a GPU.

## Inputs
| Input | Location | Size | sha256 (fresh, this archive) | Obtained by |
|---|---|---:|---|---|
| Competition training data | `data/raw/train.parquet` | 3,033,286,496 B | see `ARTIFACT_MANIFEST.md` | Kaggle competition download (network) |
| Competition test data (local placeholder) | `data/raw/test.parquet` | 4,848,729 B | see `ARTIFACT_MANIFEST.md` | Kaggle download (network); the hidden test replaces it on Kaggle |
| COCONUT 2026-11 CSV lite | `data/external/coconut/coconut_csv_lite-11-2026.zip` | 199,108,039 B | matches `data/interim/coconut_manifest.json` | COCONUT download (network) |
`data/` is git-ignored: these files and all derived assets exist on the development machine only.

## Level 1 — reproduce the final outputs from existing artifacts (feasible, ~7–10 min each, offline)
Requires `data/raw/train.parquet`, `data/raw/test.parquet` and the bundles below (hashes in `ARTIFACT_MANIFEST.md`).
```
python scripts/make_submission6.py --name <new folder name>   # sub006, bundle data/processed/submission_bundle_v6
python scripts/make_submission5.py --name <new folder name>   # sub005, bundle data/processed/submission_bundle_v5
```
Expected `submission.csv` sha256 on the local placeholder test: sub006 `8cc705e2c96865dbe0001b7d7953e2e5abdde8c8e5cd743ed392664901d42362`,
sub005 `b4b14ef8c5d6ac9b87e138d2c115d8417eff6dce16c8a614bf35e7800c65266b`. Submission folders are never overwritten, so a new name is required.
The same output is produced offline by the notebook sources under a simulated Kaggle layout:
```
python scripts/build_kaggle_bundle.py --user <kaggle-user> --system v6     # writes data/processed/kaggle_upload_v6/
python scripts/simulate_kaggle_run.py --notebook kaggle/casmi_submission_v6.py --input <dir with competition data + bundle> --working <empty dir> --report <json>
```
(`build_kaggle_bundle.py` deletes and rewrites its own `data/processed/kaggle_upload_v*` folder.) Uploading the bundle and pushing the
notebook to Kaggle requires network access and a Kaggle account.

## Level 2 — rebuild assets and re-check equivalence (feasible; hours)
```
python scripts/build_submission_assets.py           # data/processed/submission_bundle_v2 (structure_map, coconut; RDKit)
python scripts/build_fragment_asset.py --workers 4   # data/processed/fragments_v1 (~54 min measured; RDKit)
python scripts/build_sub005_bundle.py                # copies v2 assets + fragments; reads b from experiments/exp16b/results.json
python scripts/build_sub006_bundle.py                # adds experiments/exp18/model.json as rerank_model.json
python experiments/exp17/equivalence.py --official   # sub005 deployment vs exp16b (needs exp16/exp16b caches)
python experiments/exp19/equivalence.py --official   # sub006 deployment vs exp18 (needs exp18 caches)
```
The fragment asset build was deterministic in a 3,000-structure smoke test (byte-identical rebuild); the full asset's hashes are in
`data/processed/fragments_v1/frag_manifest.json`. The equivalence scripts need cached scoring outputs (`data/processed/exp12`, `exp15`,
`exp16`, `exp16b`, `exp18`), which are git-ignored and present only on the development machine.

## Level 3 — reproduce the historical experiments from raw data (possible in principle; long and fragile)
Order: `scripts/build_reference_index.py` → `scripts/build_splits.py --version v1 … v5` → `scripts/build_coconut_index.py` →
`scripts/build_submission_assets.py` → experiment scripts `experiments/<id>/run.py` in index order (each README names its inputs and caches).
Caveats:
- Later experiments read earlier experiments' caches (e.g. exp18 reads exp16/exp16b scored references); rerunning one in isolation
  requires its predecessors.
- PubChem experiments (exp07–exp10) need the full PubChem CID-Mass/CID-SMILES downloads (several GB; network) and many hours.
- Runtimes measured on the development machine: exp15 ≈ 1 h, exp16b 41 min, exp18 2 h 10 min. Two runs were interrupted by session
  ends and one by Windows paging-file limits (`experiments/exp15/RECOVERY.md`, `experiments/exp17/README.md`); caches are guarded by
  hash sidecars so resumes are safe.
- Not verified in this archive: a full from-scratch rerun on another machine.

## Which steps need network access
Only obtaining the inputs (Kaggle data, COCONUT, PubChem) and Kaggle upload/submission. Inference and all evaluation run offline.

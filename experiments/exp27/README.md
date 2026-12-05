# exp27: sub009 deployment of exp26 arm A (deployment, not science)

- **Bundle:** `data/processed/submission_bundle_v9`, built by `scripts/build_sub009_bundle.py`. It checks that exp26 chose arm A and
  that the V3_deep weights' sha matches the evaluated ones.
- **Equivalence** (`equivalence.py`, `equivalence.json`, `equivalence.log`): the deployed inference (`casmi.fprank` on bundle v9)
  reproduces exp26 exactly on all 5,050 evaluation queries: features, reciprocal ranks and per-set MRR.
- **Submission:** `submissions/sub009_exp26_v3fp`, built by `scripts/make_submission9.py`. 388 s locally; offline Kaggle simulation
  400 s, byte-identical.
- **Kaggle upload folder:** `data/processed/kaggle_upload_v9` (dataset `casmi26-bundle-v9`, notebook `casmi26-exp26-v3-fingerprint`).
  Not uploaded.

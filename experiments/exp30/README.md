# exp30: sub010 deployment of exp29 (deployment, not science)

- **Inference:** `src/casmi/cerank.py`, numpy only (RDKit-free).
- **Bundle:** `data/processed/submission_bundle_v10`, built by `scripts/build_sub010_bundle.py`. It checks that exp29's rule was met and
  that both sets of weights match the evaluated ones.
- **Equivalence** (`equivalence.py`, `equivalence.json`, `equivalence.log`): the deployed inference reproduces exp29 exactly on all 5,050
  evaluation queries: features, reciprocal ranks and per-set MRR.
  - The first attempt was killed when the Claude session ended, before it compared anything. Its logs are kept as
    `equivalence_attempt1_killed.*`.
- **Submission:** `submissions/sub010_exp29_contrastive`, built by `scripts/make_submission10.py`. 530 s locally; offline Kaggle
  simulation 621 s, byte-identical.
- **Kaggle upload folder:** `data/processed/kaggle_upload_v10` (dataset `casmi26-bundle-v10`, notebook `casmi26-exp29-contrastive`).
  Not uploaded.

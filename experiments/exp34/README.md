# exp34: sub011 deployment of exp33 (deployment, not science)

- **Inference:** `src/casmi/poprank.py` (`rerank_ce_pop`), numpy + pyarrow only. It is sub010's `casmi.cerank` ranking plus
  `z(score) + 0.15 · pop`. The sha256 of the popularity CSV is checked at load.
- **Bundle:** `data/processed/submission_bundle_v11`, built by `scripts/build_sub011_bundle.py`. It checks that exp33's rule was met,
  that the popularity file and sub010 model are the ones exp33 evaluated, and that every v10 file is unchanged.
- **Equivalence** (`equivalence.py`, `equivalence.json`, `equivalence.log`): the deployed inference reproduces exp33 exactly on all
  5,050 evaluation queries (reciprocal ranks and per-set MRR). The bundle's stored-key map equals `data/interim/structures.parquet`'s.
  It ran in 1,333 s.
- **Submission:** `submissions/sub011_exp33_popularity`, built by `scripts/make_submission11.py`. It ran locally in 284 s; the offline
  Kaggle simulation (`simulate.log`) took 269 s and its output is byte-identical (`5690757d…`).
- **Kaggle upload folder:** `data/processed/kaggle_upload_v11`, built by `scripts/build_kaggle_bundle.py --system v11`. Its notebook
  attaches `dmitriigluzdov/casmi26-pubchem-popularity-prior`.
- **Kaggle (2026-12-08, upload approved by the user):** dataset `casmi26-bundle-v11` and notebook `casmi26-exp33-popularity` v1.
  The run took 550 s, and the output is byte-identical (`5690757d…`).

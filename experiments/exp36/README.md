# exp36: sub012 deployment of exp35 (deployment, not science)

- **Inference:** `src/casmi/pcpoprank.py` (`rerank_pc_pop`), numpy + pyarrow only.
- **Bundle:** `data/processed/submission_bundle_v12`, built by `scripts/build_sub012_bundle.py`. It checks:
  - that exp35's rule was met;
  - that V3c, C1c and pc_pop are the evaluated ones;
  - that bundle v7's PubChem table is the one exp35 used.
- **Equivalence** (`equivalence.py`, `equivalence.json`): reciprocal ranks and MRR equal exp35 on all 2,554 queries of E5 ×2, E6 ×2, E7,
  E11, np_class1 and e180_class1.
  - The first two attempts ran out of memory on this 8 GB machine before comparing anything (`equivalence_attempt{1,2}_memory.*`).
  - The script was changed to load the PubChem table and fragments once.
- **Submission:** `submissions/sub012_exp35_pubchem_prior`, built by `scripts/make_submission12.py`. It ran locally in 406 s; the offline
  Kaggle simulation (`simulate.log`) took 493 s and is byte-identical (`403acc2d…`).
- **Kaggle upload folder:** `data/processed/kaggle_upload_v12`, built by `scripts/build_kaggle_bundle.py --system v12`.
- **Kaggle (2026-12-09, upload approved by the user):** dataset `casmi26-bundle-v12` and notebook `casmi26-exp35-pubchem-prior` v1.
  The output is byte-identical (`403acc2d…`).

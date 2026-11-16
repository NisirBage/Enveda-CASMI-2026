# Submission registry

Never overwrite a submission directory. Record the leaderboard score here once Kaggle returns it.

| Name | System | Git commit | np_class1 | e180_class1 | Public LB | Notes |
|---|---|---|---:|---:|---:|---|
| sub001_exp02 | exp02 ent_meanmax via `casmi.pipeline` (train-only candidates, 10 ppm, entropy mean-of-max, padded to 25) | d0c01b8 (+ pipeline commit) | 0.914 | 0.899 | pending (not yet submitted) | First submission. Kaggle notebook `nisirsanangbage/casmi26-exp02-retrieval` v2 ran in 110 s and produced a byte-identical submission.csv; the CLI submit was refused ("no access"), so it must be submitted from the notebook page. Calibrates the share of class-1 molecules: expected LB ≈ 0.9 × class-1 fraction |

Local checks for sub001: the official format rules pass; all 10,000 guesses parse under RDKit 2026.03.3; there are no duplicate scoring keys per row.
The notebook dry run on simulated `/kaggle/input` gave a byte-identical file (sha256 9e094567…), in 114 s locally.

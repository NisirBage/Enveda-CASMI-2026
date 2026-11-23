# sub005_exp16b — provenance (local only; not uploaded, not submitted)

- `submission.csv` sha256 `b4b14ef8c5d6ac9b87e138d2c115d8417eff6dce16c8a614bf35e7800c65266b`: 400 rows, 10,000 guesses (6,708 training,
  3,292 COCONUT), 0 fallback rows, all parse; 14 within-row duplicate scoring keys (tautomers; allowed).
- System: sub002's candidates re-ranked by sub002 score + 0.5 × fragment-explanation score (exp16b, rule LIN_0.5, decision rule met),
  with fragments precomputed offline (`data/processed/fragments_v1`, 753,506 structures). Equivalence with exp16b: experiments/exp17.
- `manifest.json` records `git_commit` dcba7bd with `git_code_dirty: true`: the inference code was uncommitted when it ran and is
  committed together with this file. The manifest itself was not edited.
- Offline simulation (`kaggle_simulation.json`): 418 s, 2.97 GB peak working set, byte-identical output, RDKit never loaded.
- Validation (exp16b, fresh sets): E2 P050 +0.060 ± 0.015 over sub002; class-1 guards within 0.01. Expected leaderboard effect
  ≈ +0.01 to +0.015, at or below single-submission noise: a leaderboard result could confirm a large effect but not resolve this one.
- Leaderboard: none. Upload and submission require explicit approval.

## Kaggle (2026-11-24)

- Private dataset `nisirsanangbage/casmi26-bundle-v5` created in one attempt (status ready; 13 files, sizes equal to the local bundle).
- Private notebook `nisirsanangbage/casmi26-exp16b-fragments` version 1 (internet off): status COMPLETE. Log `kaggle_run_v1.log`:
  training + COCONUT scored at 398 s, all 400 rows written at 416 s (fragment load + reranking 18 s), session about 435 s.
  Output `submission.csv` sha256 b4b14ef8..., **byte-identical** to the local file (6,708 training, 3,292 COCONUT guesses).
- **Not submitted to the competition.** Submission is done from the notebook page, by the user.

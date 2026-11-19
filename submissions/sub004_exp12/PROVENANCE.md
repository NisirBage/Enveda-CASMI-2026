# sub004_exp12 — provenance (local only; not uploaded, not submitted)

- `submission.csv` sha256 `9411ad12ca2f1b8b33d0633b846d5fb68c7f089b55bdc2ec730901eff0d30690`: 400 rows, 10,000 guesses (5,139 training,
  4,658 COCONUT, 203 generated), 0 fallback rows, all parse; 19 within-row duplicate scoring keys (tautomers; allowed).
- System: sub002 + exp12 single-edit candidates read from the precomputed asset (λ = 1.5, μ_g = 1.0). Equivalence with exp12: experiments/exp13.
- `manifest.json` records `git_commit` 4a00af4 with `git_code_dirty: true`: the inference code was uncommitted when it ran and is committed
  together with this file. The manifest itself was not edited.
- Offline simulation (`kaggle_simulation.json`): 279 s, 2.89 GB peak working set, byte-identical output, RDKit never loaded.
- Leaderboard: none. Upload and submission require explicit approval.

## Kaggle (2026-11-19)

- Private dataset `nisirsanangbage/casmi26-bundle-v4` created in one attempt (status ready; 14 files, sizes equal to the local bundle).
- Private notebook `nisirsanangbage/casmi26-exp12-generated` version 1 (internet off): status COMPLETE. Log `kaggle_run_v1.log`:
  training + COCONUT scored at 491 s, all 400 rows written at 981 s, session about 1,006 s. Output `submission.csv` sha256 9411ad12…,
  **byte-identical** to the local file (guesses: 5,139 training, 4,658 COCONUT, 203 generated).
- Unexplained, recorded rather than guessed at: the generated-candidate step (asset load + retrieval + scoring) took about 490 s on Kaggle
  against about 3 s locally and in the simulation. The log does not time the sub-steps separately. Well within the 9 h limit.
- **Not submitted to the competition.** Submission is done from the notebook page, by the user.

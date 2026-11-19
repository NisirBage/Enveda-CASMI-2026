# sub004_exp12 — provenance (local only; not uploaded, not submitted)

- `submission.csv` sha256 `9411ad12ca2f1b8b33d0633b846d5fb68c7f089b55bdc2ec730901eff0d30690`: 400 rows, 10,000 guesses (5,139 training,
  4,658 COCONUT, 203 generated), 0 fallback rows, all parse; 19 within-row duplicate scoring keys (tautomers; allowed).
- System: sub002 + exp12 single-edit candidates read from the precomputed asset (λ = 1.5, μ_g = 1.0). Equivalence with exp12: experiments/exp13.
- `manifest.json` records `git_commit` 4a00af4 with `git_code_dirty: true`: the inference code was uncommitted when it ran and is committed
  together with this file. The manifest itself was not edited.
- Offline simulation (`kaggle_simulation.json`): 279 s, 2.89 GB peak working set, byte-identical output, RDKit never loaded.
- Leaderboard: none. Upload and submission require explicit approval.

# sub006_exp18 — provenance (local only; not uploaded, not submitted)

- `submission.csv` sha256 `8cc705e2c96865dbe0001b7d7953e2e5abdde8c8e5cd743ed392664901d42362`: 400 rows, 10,000 guesses (7,953 training,
  2,047 COCONUT), 0 fallback rows, all parse; 9 within-row duplicate scoring keys (tautomers; allowed).
- System: sub002's candidates re-ranked by exp18's pairwise logistic model (11 RDKit-free features; coefficients `rerank_model.json`,
  sha256 `a388e9ab…`; exp18 decision rule met). Equivalence with exp18: experiments/exp19.
- `manifest.json` records `git_commit` fe9ffb9 with `git_code_dirty: true`: the inference code was uncommitted when it ran and is
  committed together with this file. The manifest itself was not edited.
- Offline simulation (`kaggle_simulation.json`): 582 s, 2.20 GB peak working set, byte-identical output, RDKit never loaded.
- Validation (exp18, fresh sets) vs sub005: E3 P050 +0.037 ± 0.014, P070 +0.023; class-1 guards +0.004 / +0.032 / +0.004.
- Leaderboard: none. Upload and submission require explicit approval.

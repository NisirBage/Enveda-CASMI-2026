# sub003_exp10 — provenance and readiness (local only; not uploaded, not submitted)

- `submission.csv` sha256 `447907bfdd6c84400d8836c18bad84d084695a4ce1f6ea94c0af3573e6ec6a1e` (400 rows, 10,000 guesses: 2,764 training,
  2,936 COCONUT, 4,300 PubChem; 0 fallback rows; 0 rows under 25; 12 within-row duplicate scoring keys from tautomers, allowed).
- **Code state:** `manifest.json` records `git_commit` b9ed207, but the run used uncommitted working-tree code (`pipeline2.load_external`,
  Arrow-window slicing in `score_external`, input validation; `scripts/make_submission3.py`). That code is committed in the commit
  that adds this file. `make_submission3.py` now also records `git_code_dirty`. The manifest itself was not edited (submissions are never overwritten).
- Settings (`sub003_settings.json`): λ = 1.5 (exp05), PubChem τ = 0, μ = 0.8 (exp10 selected; pre-registered rule met). Not tuned further.
- Assets (`assets_manifest.json`, `asset_audit.json`): pubchem.parquet 981,533,228 bytes, sha256 `acae574e…`, 12,323,075 structures;
  structure_map/coconut byte-identical to sub002's. Bundle total 1,047,675,289 bytes plus the `casmi` package.
- Equivalence with exp10: `experiments/exp10/bundle_equivalence.json` (details in experiments/exp10/README.md, "sub003 deployment audit").
- Simulated Kaggle run (`kaggle_simulation.json`): v3 notebook source, offline, RDKit/network/subprocess blocked, isolated interpreter,
  inputs unchanged: 345 s wall, peak working set 3.65 GB (commit 9.9 GB), 0 temp bytes, output byte-identical to `submission.csv`.
- Leaderboard: none. Upload and submission require explicit approval.

## Kaggle (2026-11-19)

- Private dataset `nisirsanangbage/casmi26-bundle-v3` created (status ready; 9 files, sizes equal to the local bundle;
  pubchem.parquet 981,533,228 bytes). Two failed attempts first: a Kaggle CLI temp-path bug with forward-slash Windows paths
  (no dataset created), then a DNS failure mid-upload; the third attempt resumed pubchem.parquet at byte 192,413,696 and succeeded.
- Private notebook `nisirsanangbage/casmi26-exp10-pubchem` version 1 (internet off): status COMPLETE. Log `kaggle_run_v1.log`:
  training + COCONUT scored in 438 s, all 400 rows written at 737 s (PubChem load + scoring ≈ 300 s on Kaggle vs 54 s locally),
  session ≈ 758 s. Output `submission.csv` sha256 447907bf… — **byte-identical** to the local file.
- **Not submitted to the competition.** The CLI can't submit for this account; submission is done from the notebook page, by the user.

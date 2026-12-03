# sub007_exp20_probe — provenance

- **`submission.csv`** (sha256 `65fd71071423be2f893729f98c5238ef56aa2fef67e0c4a3fbfee8c18456fcf5`):
  - 400 rows and 10,000 guesses: 7,334 training, 2,215 COCONUT, 451 PubChem.
  - 0 fallback rows.
  - 8 within-row duplicate scoring keys (tautomers; allowed; sub001–006 had 8–19).
- **System:**
  - Candidates: sub002's, plus PubChem candidates with NP ≥ 1 (2.32M structures).
  - Ranking: exp20's pairwise logistic model, 12 RDKit-free features. Coefficients are in `rerank_model_pc.json` (sha256 `7687f50f…`,
    L2 = 1000).
  - **exp20's decision rule was NOT met** (E6 P050 −0.01025 against a −0.01 limit).
  - This submission is an exploratory leaderboard probe, decided by the user. Its reading is fixed before upload in
    `experiments/exp20/PROBE_PROTOCOL.md` (sha256 `3ed449bc…`).
- **Equivalence with exp20:** experiments/exp21. PubChem candidates, features, ranks and official MRR are identical on all 7 sets.
- **`manifest.json`** records `git_commit` 83ec01d with `git_code_dirty: true`: the inference code was uncommitted when it ran. The
  manifest itself was not edited.
- **Offline simulation** (`kaggle_simulation.json`): 481 s, 1.86 GB peak working set (4.57 GB commit), byte-identical output, RDKit never
  loaded.
- **Validation** (exp20, fresh family-disjoint sets) vs sub006:
  - E5 P050 (PubChem-only) +0.249 ± 0.022;
  - E6 P050 −0.010, P070 −0.007;
  - E7 −0.003, np_class1 −0.001, e180 −0.001.
- **Expected public Δ vs sub006:** ≈ −0.003 + 0.249·s, where s is the hidden PubChem-only share. The probe resolves s only to about
  ±0.07.
- **Leaderboard:** public **0.284** (submitted by the user on 2026-12-03; sub006 0.285; Δ −0.001). Under the probe protocol: not distinguishable from sub006, so the final selection is sub006 + sub007. `manifest.json` was not edited.

## Kaggle (2026-12-03; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v7`, status ready. The package was uploaded as `casmi.zip` (Kaggle extracted
  it); file sizes equal the local bundle.
  - The first `datasets create` attempt with a relative `-p` path failed before uploading anything (a CLI path error). It was
    retried with an absolute path.
- **Notebook:** private `nisirsanangbage/casmi26-exp20-pubchem-probe`, version 1, internet off. Status COMPLETE. Log in
  `kaggle_run_v1.log`.
  - Timings: training + COCONUT scored at 483 s; PubChem candidates at 1,041 s; all 400 rows written at 1,164 s; session about
    1,188 s.
  - Loading the 324 MB PubChem table took about 9 min on Kaggle (6 s locally). It is the slowest step, and the total (~20 min) is the longest of sub001–007. Check the competition's run-time limit before relying on it.
- **Output:** `submission.csv` sha256 65fd7107…, **byte-identical** to the local file (7,334 training, 2,215 COCONUT, 451 PubChem
  guesses).
- Submitted by the user from the notebook page (version 1). The score is read only as
  `experiments/exp20/PROBE_PROTOCOL.md` specifies.

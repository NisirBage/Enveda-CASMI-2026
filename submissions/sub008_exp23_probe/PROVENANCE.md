# sub008_exp23_probe — provenance

- **`submission.csv`** (sha256 `2fa6dce86ea38612b76d1a9e9effc2797dfcbcd7c6f296b0a0bd9e761c973ccc`):
  - 400 rows and 10,000 guesses: 7,590 training and 2,410 COCONUT.
  - 0 fallback rows.
  - 9 within-row duplicate scoring keys (tautomers; allowed; sub006 also had 9).
- **System:**
  - Candidates: sub006's (training + COCONUT, λ 1.5).
  - Ranking: exp23's pairwise logistic model on 14 RDKit-free features: sub006's 11 plus 3 from a spectrum → Morgan-fingerprint numpy MLP.
  - Files: `fp_model.npz` (sha256 `a108eded…`, exp23 epoch 19) and `rerank_model_fp.json` (sha256 `d1182a25…`, L2 = 1000).
  - **The decision rules of exp22 and exp23 were NOT met.** exp23 had E8 P050 +0.0051 ± 0.0040 (z 1.29) against a bar of 2.5.
  - This submission is an exploratory leaderboard probe, decided by the user. Its reading is fixed before upload in
    `experiments/exp24/PROBE_PROTOCOL.md` (sha256 `88c0a705…`).
- **Equivalence with exp23:** `experiments/exp24/equivalence.json`. Fingerprint predictions, 14-feature matrices, ranks and MRR are
  identical on E8 P050, E8 P070, E9, np_class1 and e180_class1.
- **`manifest.json`** records `git_commit` 8696ac2 with `git_code_dirty: true`: the inference code was uncommitted when it ran. The
  manifest itself was not edited.
- **Offline simulation** (`kaggle_simulation.json`): 385 s, 1.97 GB peak working set (2.76 GB commit), byte-identical output. RDKit was
  never loaded; network and subprocess calls were blocked; inputs were unchanged.
- **Compared with sub006 on the local test file:** 399 of 400 rows have the same first guess, and 11 rows are fully identical. Lower ranks
  are reordered. The local test.parquet consists of training examples, so this checks format and behaviour only.
- **Expected public Δ vs sub006:** about +0.002, below the leaderboard's resolution (paired SD 0.015–0.02).
- **Leaderboard:** not submitted yet.

## Kaggle (2026-12-04; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v8`, status ready. 9 files: `casmi.zip` (the package; Kaggle extracts it) and the
  8 bundle assets.
- **Notebook:** private `nisirsanangbage/casmi26-exp23-fingerprint-probe`, version 1, internet off. The run completed in 424 s.
  Its log is `kaggle_run_v1.log`.
- **Kaggle output `submission.csv`:** sha256 `2fa6dce8…`, **byte-identical** to this folder's `submission.csv` and to the offline
  simulation.
- **Submission:** to be made by the user from the notebook page. Read the result only as `experiments/exp24/PROBE_PROTOCOL.md` specifies.

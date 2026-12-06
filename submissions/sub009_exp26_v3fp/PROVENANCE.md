# sub009_exp26_v3fp — provenance

- **`submission.csv`** (sha256 `51c7fc1d48053ce4eead729c1b4f978d56b0df18dc3e952a3ee8f6b1b7243319`):
  - 400 rows and 10,000 guesses: 7,773 training and 2,227 COCONUT.
  - 0 fallback rows.
  - 5 within-row duplicate scoring keys (tautomers; allowed).
- **System:**
  - Candidates: sub006's (training + COCONUT, λ 1.5).
  - Ranking: exp26 arm A's pairwise logistic model (L2 1000) on 14 RDKit-free features: sub006's 11 plus 3 from a spectrum →
    Morgan-fingerprint numpy MLP.
  - The MLP is exp25's V3_deep: [4096×3], 54M parameters, GPU-trained on Rachel (L40), epoch 28.
  - Files: `fp_model.npz` (sha256 `dc3719b1…`) and `rerank_model_fp.json` (sha256 `392f5c19…`).
- **Decision:** exp26's pre-registered rule (`experiments/exp26/config.json`, sha256 `1b339685…`) was **met**, with arm A chosen:
  - E10 P050 +0.0220 ± 0.0031 (z 7.2) vs sub006;
  - E10 P070 +0.0207;
  - E9 −0.006; np_class1 −0.009 (guard 0.01); e180_class1 +0.016;
  - mixture estimate +0.006 ± 0.001 under the assumed class shares.
- **Equivalence (exp27):** `experiments/exp27/equivalence.json`. The 14-feature matrices, every reciprocal rank and the MRR are identical
  to exp26 on E10 P050, E10 P070, E9, np_class1 and e180_class1 (5,050 queries).
- **`manifest.json`** records `git_commit` 8696ac2 with `git_code_dirty: true`: the inference code was uncommitted when it ran.
- **Offline simulation** (`kaggle_simulation.json`): 400 s, 2.20 GB peak working set (2.77 GB commit), byte-identical output. RDKit was
  never loaded; network and subprocess calls were blocked; inputs were unchanged.
  - Local run: 388 s, of which the V3 fingerprint step took 24 s.
- **Compared with sub006 on the local test file:** 396 of 400 rows have the same first guess, and 7 rows are fully identical. The local
  test.parquet consists of training examples, so this checks format and behaviour only.
- **Expected public Δ vs sub006:** about +0.006 under the assumed shares. That is at or below the leaderboard's resolution (paired SD
  0.015–0.02 at the public split).
- **Proposed final pair (pre-registered):** sub009 + sub006.

## Kaggle (2026-12-06; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v9`, status ready. 9 files: `casmi.zip` and the 8 bundle assets.
- **Notebook:** private `nisirsanangbage/casmi26-exp26-v3-fingerprint`, version 1, internet off. The run completed in 461 s. Its log
  is `kaggle_run_v1.log`.
- **Kaggle output `submission.csv`:** sha256 `51c7fc1d…`, **byte-identical** to this folder's `submission.csv` and to the offline
  simulation.
- **Submission:** made by the user from the notebook page (2026-12-06). **Public LB 0.305** (sub006 0.285, Δ +0.020).

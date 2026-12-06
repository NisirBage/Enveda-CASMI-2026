# sub010_exp29_contrastive — provenance

- **`submission.csv`** (sha256 `5a45dd1f7cca3349d32b7ff600a1f93f9436d2e88aa69926fae7e5ea987ed3d3`):
  - 400 rows and 10,000 guesses: 8,163 training and 1,837 COCONUT.
  - 0 fallback rows.
  - 4 within-row duplicate scoring keys (tautomers; allowed).
- **System:**
  - Candidates: sub006's (training + COCONUT, λ 1.5).
  - Ranking: exp29's pairwise logistic model (L2 1000) on 16 RDKit-free features:
    - sub006's 11;
    - 3 from exp25's V3_deep spectrum → fingerprint MLP;
    - 2 from exp29's contrastive spectrum–molecule embedding (JESTR-style; spectrum tower from V3, molecule MLP on Morgan bits;
      Rachel L40, epoch 1).
  - Files: `fp_model.npz` (sha256 `dc3719b1…`), `ce_model.npz` (sha256 `a32cf5a9…`), `rerank_model_ce.json`.
- **Decision:** exp29's pre-registered rule (`experiments/exp29/config.json`, sha256 `a56cd7dd…`) was **met**, against sub009:
  - E10 P050 +0.0310 ± 0.0053 (z 5.9; bar 3 SE, second use of E10, disclosed);
  - E10 P070 +0.0250;
  - E9 +0.010; np_class1 +0.012; e180_class1 −0.007 (guard 0.01);
  - mixture +0.008 ± 0.0015 under the assumed class shares.
- **Equivalence (exp30):** `experiments/exp30/equivalence.json`. The 16-feature matrices, every reciprocal rank and the MRR are identical
  to exp29 on E10 P050, E10 P070, E9, np_class1 and e180_class1 (5,050 queries).
- **`manifest.json`** records `git_commit` with `git_code_dirty: true`: the inference code was uncommitted when it ran.
- **Offline simulation** (`kaggle_simulation.json`): 621 s, 3.26 GB peak working set (2.88 GB commit), byte-identical output. RDKit was
  never loaded; network and subprocess calls were blocked; inputs were unchanged.
  - Local run: 530 s; the fingerprint plus embedding step took 35 s.
- **Compared with sub009 on the local test file:** 397 of 400 rows have the same first guess, and 6 rows are fully identical. The local
  test.parquet consists of training examples, so this checks format and behaviour only.
- **Expected public Δ vs sub009:** about +0.008 under the assumed shares, within the leaderboard's noise (paired SD 0.015–0.02).
- **Proposed final pair (pre-registered):** sub010 + sub009.

## Kaggle (2026-12-06; upload approved by the user)

- **Dataset:** private `nisirsanangbage/casmi26-bundle-v10`, status ready. 10 files: `casmi.zip` and the 9 bundle assets.
- **Notebook:** private `nisirsanangbage/casmi26-exp29-contrastive`, version 1, internet off. The run completed in 496 s. Its log is
  `kaggle_run_v1.log`.
- **Kaggle output `submission.csv`:** sha256 `5a45dd1f…`, **byte-identical** to this folder's `submission.csv` and to the offline
  simulation.
- **Submission:** made by the user from the notebook page on 2026-12-06. **Public LB 0.287** (sub009 0.305, sub006 0.285). Δ vs sub009
  is −0.018, about 1 public SD; the expected Δ was about +0.008. The pre-registered final pair sub010 + sub009 is unchanged.

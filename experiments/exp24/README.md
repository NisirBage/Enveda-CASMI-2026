# exp24: sub008 deployment (exp23 fingerprint system), leaderboard probe

**Status:** deployment verified; not uploaded yet. This is a probe under `PROBE_PROTOCOL.md`, written before the build. exp22's and
exp23's "rule not met" verdicts stand.

- **Code:**
  - `src/casmi/fprank.py`: query fingerprint spectra, predictions, candidate fingerprint maps, `rerank_fp`.
  - `scripts/build_sub008_bundle.py` → `data/processed/submission_bundle_v8`: sub006's assets plus `fp_model.npz` and
    `rerank_model_fp.json`.
  - `scripts/make_submission8.py`, `kaggle/casmi_submission_v8.py`, and `build_kaggle_bundle.py --system v8`.
- **Equivalence** (`equivalence.py`, `.json`, `.log`): identical to exp23 on all 5 evaluation sets. Fingerprint predictions match
  bit-for-bit (maximum absolute difference 0.0), and the 14-feature matrices, ranks and MRR match.
- **Local submission:** `submissions/sub008_exp23_probe/`, 383 s locally, 2.15 GB peak memory. The fingerprint step adds about 3 s.
- **Offline simulation:** 385 s and byte-identical output (`2fa6dce8…`); details in `PROVENANCE.md`.
- 59 unit tests pass.

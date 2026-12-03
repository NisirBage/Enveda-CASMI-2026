# exp21: sub007 deployment — exp20's PubChem + 12-feature reranker, RDKit-free (leaderboard probe)

**This is an implementation and equivalence experiment, not a new scientific experiment.**
- **Reference:** exp20. Model `experiments/exp20/model.json` (sha256 `7687f50f…`, L2 = 1000, 12 features).
- **Why it exists:** exp20's pre-registered decision rule was **not met** (E6 P050 loss 0.01025 > 0.01). This deployment exists only
  because the user chose an exploratory leaderboard probe. Its reading is fixed in advance by `experiments/exp20/PROBE_PROTOCOL.md`
  (sha256 `3ed449bc…`).
- **What did not change:** no feature, coefficient, candidate rule or ordering.
- **Status:** identical to exp20 on all 7 evaluation sets, and the offline simulation is byte-identical. Local only: nothing has been
  uploaded, submitted or pushed.

## Assets
- **`fragments_pc_v1`** (`scripts/build_pubchem_fragment_asset.py`): `casmi.fragments.fragment_masses`, unchanged, run on every
  distinct SMILES of `data/processed/exp20/pubchem_np1.parquet` (sha256 `1cfa61d1…`).
  - Size: 2,319,979 structures and 275,758,651 fragment masses (int32 mass×1e5, round trip asserted). One structure has no fragments.
  - Files: index 44 MB and masses 455 MB, prefix `pcfrag`.
  - Build: RDKit 2026.03.3 on 4 workers. The runtime was 45,410 s wall, but the machine slept for about 6.6 h in the middle. The
    structures are sorted by size, so the last 5% took most of the compute.
- **Bundle `submission_bundle_v7`** (`scripts/build_sub007_bundle.py`): sub006's assets, plus `pubchem_np1.parquet` (324 MB), the
  `pcfrag_*` files and `rerank_model_pc.json`. The script checks:
  - that exp20's rule is recorded as not met;
  - that the probe protocol exists;
  - that the PubChem fragment asset was built from the same table.

  The Kaggle dataset folder is 1.1 GB.

## Inference
`src/casmi/pcrank.py`, step by step:
1. **Candidates.** `pipeline2.score_external` runs on the NP ≥ 1 table (PubChem candidates).
2. **Fragment loading.** `FragmentAsset(prefix="pcfrag", only=…)` loads fragments only for the PubChem structures that appear.
3. **Features.**
   - `candidate_features` covers training and COCONUT candidates.
   - `pubchem_rows` covers PubChem candidates.
   - `combine_pc` merges the two, giving 12 features.
4. **Ranking.** Candidates are scored with `PairwiseLogistic.score` and ordered by (−score, |ppm|, hash). The top 25 are kept and padded
   as in `pipeline2.merge`.

Entry points: `scripts/make_submission7.py` and `kaggle/casmi_submission_v7.py` (`build_kaggle_bundle.py --system v7`).
`FragmentAsset` gained the `prefix` and `only` arguments; its defaults are unchanged.

## Equivalence with exp20 (`equivalence.py --official` → `equivalence.json`, `equivalence.log`)
| Set | Queries | PubChem candidates = exp20 cache | 12-feature matrices = exp20 cache | Ranks = exp20 committed | Official MRR (deploy; exp20) |
|---|---:|---:|---:|---:|---:|
| E5 P050 | 300 | 300 | 300 | 300 | 0.2600 (0.2600) |
| E5 P070 | 300 | 300 | 300 | 300 | 0.2692 (0.2692) |
| E6 P050 | 300 | 300 | 300 | 300 | 0.2925 (0.2925) |
| E6 P070 | 300 | 300 | 300 | 300 | 0.3200 (0.3200) |
| E7 | 300 | 300 | 300 | 300 | 0.8828 (0.8828) |
| np_class1 | 250 | 250 | 250 | 250 | 0.8542 (0.8542) |
| e180_class1 | 500 | 500 | 500 | 500 | 0.9069 (0.9069) |

There is no discrepancy (`all_identical: true`). The check took 3,727 s and peaked at 2.38 GB.

## Local submission and offline simulation (measured)
| | Local (`make_submission7.py`) | Simulated Kaggle (v7 notebook) |
|---|---|---|
| Molecules / guesses | 400 / 10,000 (7,334 training, 2,215 COCONUT, 451 PubChem); 0 fallback rows; 8 within-row duplicate keys | same file |
| Time | 732 s (scoring 566; PubChem candidates 6; fragment load 32; reranking 128) | 481 s |
| Peak memory | 2.21 GB | 1.86 GB working set (4.57 GB commit) |
| Disk / environment | — | 0 temp bytes; 0.43 MB written; inputs unchanged; RDKit never loaded; network and subprocess blocked |
| `submission.csv` sha256 | `65fd7107…` | **byte-identical** |

## Limitations
- exp20's rule was not met, and that stands. This is a probe, read only as `PROBE_PROTOCOL.md` specifies.
- The PubChem-only effect (E5 +0.249) is measured on public-library, non-timsTOF spectra. Its transfer to the hidden test is the
  unknown being probed.

# exp17: sub005 deployment — exp16b's fragment reranking from an offline-precomputed asset

**Implementation and equivalence experiment, not a new scientific experiment.** Reference: exp16b (commit `dcba7bd`), selected rule
LIN_0.5 (sub002 score + 0.5 × fragment-explanation score). No change to the fragment function, the score, the rule or the weights;
b = 0.5 and λ = 1.5 are read from exp16b / exp05. **Status: identical to exp16b at every stage on all 9 sets; RDKit-free inference
verified offline. Local only — nothing uploaded, submitted or pushed.**

## Fragment asset (`scripts/build_fragment_asset.py` → `data/processed/fragments_v1/`, git-ignored)
- Every structure that can be a candidate: the 277,566 `structure_map` SMILES (training candidates) and the 477,224 COCONUT SMILES,
  deduplicated → **753,506 structures**, **96,164,162 fragment masses**; 134 structures have no fragments (their fragment score is 0,
  exactly as `fragment_masses` returns).
- Encoding: mass × 1e5 as int32; converting back reproduces the float64 masses of `fragment_masses` exactly (asserted for every batch;
  also verified on all 13.5M masses cached by exp16/exp16b before the build).
- Files: frag_masses 180.2 MB (`126028cf…`), frag_index 15.6 MB (`a5b02aa5…`); `frag_manifest.json`. A 3,000-structure smoke build
  was byte-identical on rebuild.
- Build history: the first full build was interrupted at 740,000 / 753,506 when the session ended (log kept as
  `build_fragments_v1_attempt1_interrupted.log`; outputs are only written at the end, so nothing partial was used). The rerun
  completed in 3,240 s (4 workers) — `build_fragments_v1.log`.

## Inference (`src/casmi/fragrank.py`; numpy + pyarrow only)
`FragmentAsset` (a candidate missing from the asset raises KeyError) → `query_spectra` (pipeline2 cleaning) → `rerank_lin`
(exp16b's LIN rule: items as `merge`, fragment score = mean over the molecule's spectra, combined = base + b × fragment score, order by
score, |ppm|, hash; top 25, padded as `merge`). Entry points: `scripts/make_submission5.py`, `kaggle/casmi_submission_v5.py`; bundle
`scripts/build_sub005_bundle.py` (+ `build_kaggle_bundle.py --system v5`). Tests: `tests/test_fragrank.py`.

## Equivalence with exp16b (`equivalence.py --official` → `equivalence.json`, `equivalence.log`)
Query spectra are taken in sorted row order (as a submission's test table), not in exp16b's original order; equality below shows
this ordering does not change any score.

| Set | Queries | Candidates | Fragment arrays equal | Fragment scores exactly equal | Top-25 = reference | Ranks = exp16b committed (LIN_0.5 / R0) | b = 0 equals sub002 | Official MRR |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| T_P050 | 300 | 29,776 | all | all | 300 | 300 / 300 | 300 | 0.2888 |
| G1 | 300 | 29,824 | all | all | 300 | 300 / 300 | 300 | 0.8269 |
| E1 | 300 | 33,695 | all | all | 300 | 300 / 300 | 300 | 0.8280 |
| **E2_P050** | 300 | 33,168 | all | all | 300 | 300 / 300 | 300 | **0.3047** |
| E2_P070 | 300 | 33,203 | all | all | 300 | 300 / 300 | 300 | 0.3531 |
| A_P050 | 250 | 22,136 | all | all | 250 | 250 / 250 | 250 | 0.3382 |
| A_P070 | 250 | 22,191 | all | all | 250 | 250 / 250 | 250 | 0.4090 |
| np_class1 | 250 | 22,215 | all | all | 250 | 250 / 250 | 250 | 0.8234 |
| e180_class1 | 500 | 65,271 | all | all | 500 | 500 / 500 | 500 | 0.9038 |

All official MRRs equal exp16b's `results.json` (to its 4 decimals). **No discrepancy.**

## Local submission and offline simulation (measured)
| | Local (`make_submission5.py`) | Simulated Kaggle (`simulate_kaggle_run.py`, v5 notebook) |
|---|---|---|
| Molecules / guesses | 400 / 10,000 (6,708 training, 3,292 COCONUT); 0 fallback rows; all parse | same file |
| Time | 516.6 s (sub002 scoring 492.2; fragment load 2.3; reranking 22.0) | 418 s |
| Peak memory | 2.67 GB | 2.97 GB working set (2.64 GB commit) |
| Disk / environment | — | 0 temp bytes; 0.44 MB written; inputs unchanged; RDKit never loaded; network and subprocess blocked |
| `submission.csv` sha256 | `b4b14ef8…` | **byte-identical** |

Bundle 250 MB. The first local-submission attempt left only an empty `submissions/sub005_exp16b` folder (it ended before writing
anything, when the tool call running it was cut off; no error output was captured); the empty folder was removed and the rerun completed.
Kaggle run time is an estimate, not a measurement: earlier systems ran about 1.5–2× slower there than locally.

## Reproduction
```
python scripts/build_fragment_asset.py --workers 4
python experiments/exp17/equivalence.py --official
python scripts/build_sub005_bundle.py
python scripts/make_submission5.py --name sub005_exp16b
python scripts/build_kaggle_bundle.py --user <kaggle-user> --system v5
python scripts/simulate_kaggle_run.py --notebook kaggle/casmi_submission_v5.py --input <sim input dir> --working <empty dir> --report <json>
```

## Limitations
- exp16b's caveats apply unchanged: fresh evaluation on non-timsTOF spectra; the gain is for COCONUT-reachable class 2 at low proximity;
  the expected leaderboard effect (≈ +0.01 to +0.015) is at or below single-submission noise.

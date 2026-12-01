# Archive audit

Date 2026-11-26. Repository state at start: branch `m1/scoring-identity`, HEAD `09ebaf4b5b62311580c1540bca186d8c001522e8`, working tree
clean, no untracked files. State at end: the only change is the new untracked folder `reports/final_archive_2026/`; no tracked file was
modified (`git status --short` → `?? reports/final_archive_2026/`). Nothing was committed, pushed, uploaded or submitted; no network access.

## Files created (all in `reports/final_archive_2026/`)
`README.md`, `FINAL_TECHNICAL_REPORT.md`, `MODEL_CARD.md`, `EXPERIMENT_INDEX.md`, `REPRODUCIBILITY.md`, `LIMITATIONS_AND_OPEN_QUESTIONS.md`,
`FINAL_DECISION.md`, `ARTIFACT_MANIFEST.md`, `artifact_hashes.json`, `ARCHIVE_AUDIT.md`.

## Files inspected
`experiments/REGISTRY.md`, `submissions/REGISTRY.md`, `reports/FINAL_MODEL_SELECTION.md`, `requirements.txt`, the experiment READMEs
(exp01–exp19 as listed in `EXPERIMENT_INDEX.md`), `experiments/exp15/RECOVERY.md`, configs and results of exp16b and exp18,
`experiments/exp17/equivalence.json`, `experiments/exp19/equivalence.json`, both submission folders (manifest, assets manifest,
simulation report, Kaggle log, provenance, submission), `data/processed/submission_bundle_v5/`, `data/processed/submission_bundle_v6/`,
`data/processed/fragments_v1/`, the Kaggle upload folders and downloaded Kaggle outputs, `data/interim/coconut_manifest.json`, the raw
competition files, and the installed package versions in `.venv`.

## Integrity checks performed
| Check | Result |
|---|---|
| Fresh SHA-256 of 68 artifacts (submissions, bundles, fragment asset, model, source modules, notebooks, inputs, evidence files) | all present; values in `artifact_hashes.json` / `ARTIFACT_MANIFEST.md` |
| Fresh hashes vs 49 recorded values (submission manifests, asset manifests, Kaggle upload folders, fragment manifest, COCONUT manifest, Kaggle outputs, sub002 manifest, `test.parquet` hash in submission manifests) | **49 / 49 match; no discrepancy** |
| sub006 `submission.csv` = manifest = Kaggle output | yes, `8cc705e2…` |
| sub005 `submission.csv` = manifest = Kaggle output | yes, `b4b14ef8…` |
| sub006 model identical in exp18, bundle v6 and Kaggle upload folder | yes, `a388e9ab…` (also checked in `reports/FINAL_MODEL_SELECTION.md`: L2 and all 11 coefficients equal exp18's results) |
| exp17 and exp19 equivalence records | `all_identical: true` in both (recorded results; not re-executed) |
| Registry scores | sub002 0.237, sub005 0.284, sub006 0.285 in `submissions/REGISTRY.md`; the same values everywhere in this archive |

## Document consistency checks
| Check | Result |
|---|---|
| Primary sub006 / backup sub005 in every document | consistent (automated pattern search; hits reviewed by hand) |
| Leaderboard difference described as not evidence of superiority | yes; the only "outperforms" phrase is in `FINAL_DECISION.md` under "Not claimed" |
| No validation result described as a leaderboard result | reviewed; results are labelled [fresh], [guard, reused], [post hoc] or [LB] in the technical report |
| Reused guards (np_class1, e180_class1) never called independent validation | reviewed; called "reused guards" throughout |
| Post-hoc analyses (exp11 np_class2, exp14 supplement, exp15 LB check, exp16 LIN_0.5 observation) not called pre-registered | reviewed |
| No claim of novel-molecule identification | the only such phrase is in `MODEL_CARD.md` under "Inappropriate claims" |
| Every backticked path in the documents exists | 219 paths checked; 216 exist; the other 3 are intentional wildcards (`experiments/exp*/README.md`, `submissions/sub00*/PROVENANCE.md`) that match existing files |
| Every stated hash has a source | all hashes come from `artifact_hashes.json` (fresh); recorded values are only quoted as "recorded" in `ARTIFACT_MANIFEST.md` |

## Checks not performed, and why
- Reproduction at levels 1–3 (`REPRODUCIBILITY.md`): not executed — the task is documentation only and forbids new runs.
- Kaggle-side re-execution and dataset re-download: not done — no network access permitted.
- Private-leaderboard outcome: unknown until the competition ends.
- Re-running exp17/exp19 equivalence: not done (recorded results inspected instead).

## Discrepancies and historical inconsistencies (documented, not repaired)
- No hash discrepancy.
- `submissions/REGISTRY.md`: sub001's local-check notes are placed inside the results table, and several "Git commit" cells read
  "(this commit)" instead of a hash (cosmetic; each submission's `manifest.json` holds the commit).
- Submission manifests for sub005 and sub006 record dirty working trees (`dcba7bd`, `fe9ffb9`); documented in their `PROVENANCE.md`
  files, with committed code reproducing the outputs byte for byte.

## Verdict
**PASS** — the archive is internally consistent, every artifact hash matches its recorded value, and no existing file was modified.
Reproduction from scratch on another machine remains **NOT VERIFIED** (outside the scope of this documentation task).

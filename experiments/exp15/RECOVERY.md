# exp15 — interrupted-run recovery report

Audit date 2026-11-21. Pre-registration: `config.json`, sha256 `503572bf…` (unchanged). No scientific change was made during recovery:
population definitions, thresholds, exclusion rule, systems and analysis are as pre-registered. The two code fixes below were made
*before* the interrupted attempt and are reported here because they are part of this run's history.

## 1. Attempts and their state

| Attempt | Log (preserved) | What happened | Outcome |
|---|---|---|---|
| 1 | `run_attempt1_failed.log` | Ran to the class-variant stage. Its pre-registered nearest-relative check failed for population A (max nearest remaining relative 0.746 at P070 and P050). Then crashed (`WinError 1450`) sending 154,543 SMILES to a worker pool. | Failed. **Defect found:** the proximity cache kept only each answer's top 300 keys, so answers with > 300 relatives above the threshold got truncated exclusion sets. |
| — | — | Fixes before attempt 2 (no design change): keep every key with Tanimoto ≥ 0.45 (+ top 300) → `proximity_v2.pkl` (v1 kept as `proximity_v1_truncated.pkl`); scoring caches carry an exclusion-set sha256 sidecar and are rescored on mismatch; official keys for the class-3 PubChem filter are computed on each ranked list to depth 100 (exact for MRR@25) instead of on every same-composition window candidate; pool work is chunked. A first relaunch failed to start (a `"\n"` escape had become a literal newline in `run.py`); fixed, nothing ran. | — |
| 2 | `run_attempt2_interrupted.log` | Started 2026-11-19 ~19:35. Recomputed proximity, rescored A_np P100/P070/P050 and B_e180 P100, then began rescoring B_e180/P070. Last log line 2026-11-19 20:01:55 (reference loading for B_e180/P070), no traceback. | **Interrupted** when the previous session ended. At audit time no Python process was running (process table: 0 `python.exe`). Exit code unavailable. |
| 3 (resume) | `run_attempt3_pagingfile.log` | Launched 2026-11-21 with the same `run.py` (sha256 `de26c217…`, recorded in `resume_code_hashes.txt`) and config, 6 workers. Reused the 4 verified caches; rescored B_e180/P070 and P050 (both passed their checks); then failed in the class-variant stage: `ImportError … The paging file is too small` in RDKit workers, with OpenBLAS allocation warnings (7.5 GB RAM; 18 of 30 GB commit already in use by other processes). | Failed (resources). No result file written; only hash-recorded scoring caches and the official-key cache persisted. |
| 4 (resume) | `run.log` | Same `run.py` and config, `--workers 2`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` (memory only; no effect on results). All six caches hash-matched, so nothing was rescored. | **Completed**, exit code 0, 610 s, peak 3.1 GB, no error or OpenBLAS line in the log. `results.json` sha256 `879ec44e…`, `per_molecule.csv` `05a31533…` (2,802 rows). |

## 2. Stages (verified from artifacts, not from log lines)

| Stage | Artifact | Belongs to attempt 2 | Status |
|---|---|---|---|
| Population A / B sampling | `populations.json` (19:34:56) — A 250 molecules / 1,183 spectra; B 217 / 1,009 | yes (deterministic; identical counts in both logs) | complete |
| Proximity | `data/processed/exp15/proximity_v2.pkl` (19:39:56) | yes | complete; completeness verified (below) |
| Masked reference + scoring A_np P100 / P070 / P050 | `scored_A_np_P*.pkl` + `.excl_sha256` (19:45–19:54) | yes | complete, hash-matched |
| Masked reference + scoring B_e180 P100 | `scored_B_e180_P100.pkl` + sidecar (20:01) | yes | complete, hash-matched |
| B_e180 P070 | only `scored_B_e180_P070.pkl.superseded` (attempt 1) | — | missing at audit time → rescored in attempt 3 (`scored_B_e180_P070.pkl` + sidecar `7d028166…`, 2026-11-21 00:30) |
| B_e180 P050 | `scored_B_e180_P050.pkl` from attempt 1, no sidecar | no | not usable at audit time (no hash record; exclusion set recomputed to the same `95f7d00c…`, 1,688 keys) → attempt-1 file superseded and rescored in attempt 3 (+ sidecar, 00:35) |
| Class variants, PubChem / generation filtering, sub001–sub004 ranks, official-key checks, class-3 zero checks, results | none at audit time | — | completed in attempt 4 (`results.json`, `per_molecule.csv`) |

## 3. Cache and exclusion-hash audit (`recovery_audit.py` → `recovery_audit.json`)

| Cache | Excluded keys | Exclusion sha256 (recomputed from proximity_v2) | Sidecar matches | Usable |
|---|---:|---|---|---|
| A_np/P100 | 250 | `6da0773f…` | yes | yes |
| A_np/P070 | 2,027 (attempt 1: 1,797, truncated) | `25fb308a…` | yes | yes |
| A_np/P050 | 10,681 (attempt 1: 6,221, truncated) | `6230ed2f…` | yes | yes |
| B_e180/P100 | 217 | `b29f781b…` | yes | yes |
| B_e180/P070 | 280 | `7d028166…` | no cache at audit → rescored (attempt 3), sidecar matches | yes (attempt 4 reused it) |
| B_e180/P050 | 1,688 | `95f7d00c…` | no sidecar at audit → rescored (attempt 3), sidecar matches | yes (attempt 4 reused it) |

Attempt-1 caches were never reused silently: every one was moved to `*.superseded` when its exclusion hash was missing or different.

## 4. Invariants

| # | Invariant | Result | Evidence |
|---|---|---|---|
| 1 | Config hash equals pre-registration | **PASS** | `503572bf…` (`recovery_audit.json`) |
| 2 | Every reused scoring cache's exclusion hash matches the reference used | **PASS** for the 4 reused caches; the other 2 are rescored | sidecars vs recomputed hashes |
| 3 | No failed-attempt result reused without passing the hash check | **PASS** | attempt-1 caches → `*.superseded`; B_e180/P050 (no sidecar) will be superseded by the guard |
| 4 | Population A proximity checked on complete, untruncated data | **PASS** | 50 random answers (25 per population) recomputed from all 277,566 structures: 0 missing or different relatives ≥ 0.45 |
| 5 | Nearest remaining relative below threshold for every held-out answer | **PASS** | max nearest: A P070 0.699, A P050 0.496, B P070 0.698, B P050 0.493 (all answers have a remaining relative in the stored lists) |
| 6a | No held-out structure among spectral neighbours or training candidates | **PASS**, all 6 references (0 / 0) | `recovery_audit.json` (4 caches) and `results.json` `masks_and_leakage` (all 6) |
| 6b | Generation seeds | **PASS by construction**: seeds are exactly the neighbour structures checked in 6a | — |
| 6c | No answer among PubChem-derived candidates after official-key filtering | **PASS** | depth-100 filter removed 30 / 28 / 22 PubChem answer copies (A P100 / P070 / P050), 0 for B; sub003 class-3 MRR exactly 0 on all 6 sets (`results.json` `checks`) |
| 7 | sub002 and sub003 score exactly 0 on every class-3 set | **PASS**, all 6 | `results.json` `checks` |
| — | sub001 scores 0 everywhere (no training spectrum of any answer remains) | **PASS**, all 12 sets | `results.json` `checks` |
| — | Cross-check with earlier experiments | **PASS**: A_np/P100 class 2 reproduces exp14's np_class2 (sub002 0.4481, sub003 0.4337, sub004 0.4306) and class 3 sub004 reproduces exp12's np_class3 (0.1131) | `results.json` |

## 5. Recovery action
**C — process terminated, outputs recoverable.** The unchanged `run.py` was relaunched (attempt 3); its hash guard reused the four
verified caches and rescored B_e180/P070 and P050, then failed on Windows commit (paging-file) limits. Attempt 4 reran the same code
with 2 workers and single-threaded BLAS (memory settings only); all six caches hash-matched, nothing was rescored, and the remaining
stages completed. All earlier logs (`run_attempt1_failed.log`, `run_attempt2_interrupted.log`, `run_attempt3_pagingfile.log`), the
v1 proximity cache and every superseded cache are kept. Nothing was deleted; no scientific logic was changed during recovery.

## 6. Limitations and next decision
- Defects found and fixed during exp15 (before or during recovery, never by changing the design): truncated proximity lists (attempt 1;
  caught by the pre-registered nearest-relative check), a broken string escape in an edit (no run), and resource limits (attempts 1, 3).
- The class-3 PubChem removal uses official keys on ranked lists to depth 100 rather than on every window candidate. It is exact for
  MRR@25 (and the sub003 class-3 zero check confirms it), but `database_coverage_P100.answer_in_pubchem_window_by_fast_key` counts
  fast-key matches only, and for population A it is low (5.6%) because PubChem candidates already present in COCONUT are skipped by
  design.
- The pre-registered results (`results.json`) are complete and every invariant passes. They have not been interpreted here; the next
  decision is the review of the stratified results against the predictions written in `config.json`. No new experiment or method
  before that review.

# exp10: PubChem candidates on top of sub002 — NP threshold chosen by downstream MRR@25

**Status: done and independently audited. The pre-registered decision rule is met by the selected configuration
(NP ≥ 0, μ = 0.8): objective +0.040 (paired SE 0.0054, z = 7.3), np_class1 cost 0.021 (limit 0.03).
This is a validation result, not a leaderboard result. No sub003 has been built or submitted.**

- Parents: exp05 (sub002 ranker, λ = 1.5), exp09 (PubChem stage 3, keys for NP ≥ −0.5).
- Pre-registration: `config.json`. SHA-256 `c30b1e73cce05abc1deba7bbdf1924f9b45147612a90657b80df84c70c29325b`,
  last modified 2026-11-18 19:59:11 (+05:30), before the run started (`run.log` created 20:01:58) and unchanged since
  (same hash in `original_run/SHA256SUMS`, taken right after the run). Git: branch `m1/scoring-identity`, parent commit 6bf2307;
  the config was not committed before the run, so the timestamp and the hash are the integrity evidence, not git history.
- Code: `run.py` (experiment), `audit.py` (independent reconstruction, written while the run was in progress),
  `src/casmi/pipeline2.py` (`score_external`, `merge(external=, ext_mu=, ext_tau=)`; default behaviour unchanged),
  `src/casmi/fingerprints.py`, `scripts/build_splits.py` (splits_v5 = v4 + `pc_gap`). Tests: 47 pass (2 new).
- Runtime 4,110 s (6 workers), peak 3.7 GB. Caches (git-ignored) in `data/processed/exp10/`: rescored sets, the 24,761,905-row
  PubChem candidate table (one row per fast InChIKey14, max NP then smallest CID), fingerprints for the 2,467,206 candidates
  inside the query windows (no all-zero fingerprints), 45,363 official keys (no failures).
- Original outputs preserved before the audit: `original_run/` (`results.json`, `per_molecule.csv`, `run.log`, `config.json`, `SHA256SUMS`).

## Query sets (splits_v5)

| Set | n | Role | Exclusions |
|---|---:|---|---|
| e180_class1 | 500 | class 1 (objective) | none |
| np_class1 | 250 | class 1 in the test domain (decision constraint) | none |
| rare_np_class2 | 500 | class 2 reachable in COCONUT (objective) | none |
| np_class2 | 250 | check only | none |
| **pc_gap** (new) | **476** | class 2 outside COCONUT (objective) | 200 exp06b calibration molecules; top NP bin had only 26 molecules (planned 50), so 476 not 500 |

All v4 tables are byte-identical inside v5 (queries, query molecules, exclusions, folds). No query was dropped: every set has
all its molecules scored and ranked in every configuration.

**Known imprecision of `pc_gap` (found by the audit, definition not changed):** the set excludes COCONUT by *fast*
InChIKey14, but the official key normalises tautomers. 10 of 476 molecules (2.1%) are COCONUT tautomers under the official
key; they explain the non-zero PubChem-off MRR on pc_gap (0.0142). They are reachable by sub002 and stay in the set.

## Regression: PubChem off vs exp05 (sub002)

Candidate level, four v4 sets: same molecules, identical training and COCONUT candidate lists, **max |Δs1| = max |Δs2| = 0.0**,
0 changed top-25 predictions, MRR identical to exp05's to full precision (0.89068, 0.83005, 0.39876, 0.44807). Tolerance needed: none.

## Results (MRR@25; paired difference vs PubChem off; SE = sd(d)/√n over queries; 95% CI = ±1.96 SE)

Full grid for all sets: `audit_per_config.csv`. The μ = 0.8 column and the runner-up:

| Config | pc_gap | rare_np_class2 | np_class1 | e180_class1 | np_class2 | Objective |
|---|---:|---:|---:|---:|---:|---:|
| off (sub002) | 0.014 | 0.399 | 0.830 | 0.891 | 0.448 | 0.3433 |
| τ=2, μ=0.8 | 0.042 | 0.397 | 0.827 | 0.891 | 0.452 | 0.3536 |
| τ=1.5, μ=0.8 | 0.075 | 0.395 | 0.815 | 0.890 | 0.450 | 0.3660 |
| τ=1, μ=0.8 | 0.101 | 0.392 | 0.813 | 0.890 | 0.443 | 0.3748 |
| τ=0.5, μ=0.8 | 0.113 | 0.387 | 0.809 | 0.889 | 0.440 | 0.3779 |
| **τ=0, μ=0.8 (selected)** | **0.134** | **0.380** | **0.809** | **0.888** | **0.434** | **0.38291** |
| τ=−0.5, μ=0.8 | 0.137 | 0.373 | 0.807 | 0.886 | 0.427 | 0.3810 |
| τ=−0.5, μ=0.6 (runner-up) | 0.115 | 0.397 | 0.821 | 0.889 | 0.454 | 0.38290 |

μ = 1.0 is worse everywhere (rare_np_class2 drops by 0.08–0.11 at τ ≤ 1).

Selected vs off, per set (n, mean Δ, SE, 95% CI, median Δ, better/worse/tied, bootstrap 95% CI):

| Set | n | Δ | SE | 95% CI | median | better / worse / tied | bootstrap CI |
|---|---:|---:|---:|---|---:|---|---|
| pc_gap | 476 | **+0.120** | 0.013 | [+0.094, +0.145] | 0 | 115 / 0 / 361 | [+0.095, +0.145] |
| rare_np_class2 | 500 | −0.019 | 0.004 | [−0.027, −0.011] | 0 | 3 / 83 / 414 | [−0.027, −0.011] |
| np_class1 | 250 | −0.021 | 0.008 | [−0.037, −0.005] | 0 | 1 / 13 / 236 | [−0.038, −0.007] |
| e180_class1 | 500 | −0.003 | 0.0015 | [−0.006, −0.000] | 0 | 0 / 8 / 492 | [−0.006, −0.001] |
| np_class2 (check) | 250 | −0.014 | 0.008 | [−0.030, +0.001] | 0 | 4 / 51 / 195 | [−0.030, +0.002] |
| **Objective** | 1,476 | **+0.0396** | 0.0054 | [+0.029, +0.050] | | | |

Pairing: per molecule (query molecule = unit; its spectra are aggregated by the ranker), same molecule in both arms.
Objective SE combines the three objective sets as independent: √((0.2·SE_e180)² + (0.4·SE_rare)² + (0.4·SE_gap)²).
Bootstrap: resampling unit = molecule, 5,000 replicates per set, seed 20261116, percentile interval.
Medians are 0 everywhere because most molecules are unchanged; the effect is carried by the minority that change.

## Pre-registered decision (recomputed independently)

| Criterion | Value | Met |
|---|---|---|
| Selection: argmax of 0.2·e180 + 0.8·(0.5·rare + 0.5·pc_gap) | τ = 0, μ = 0.8 (audit and run.py agree) | — |
| Gain > 2 paired SE | +0.0396 > 2 × 0.0054 = 0.0108 | **yes** |
| np_class1 cost ≤ 0.03 | 0.0209 | **yes** |

Independent reconstruction: all 19 configurations × 5 sets recomputed from caches by `audit.py` match `results.json`
exactly (0 mismatches at 1e-12); the official scorer equals the key-based MRR for both the selected and the off configuration on
all five sets (difference 0.0000). Grid complete: 7 thresholds (off + 6) × 3 μ = 19 configurations, none missing or duplicated.

### Ambiguity: a near-tie for selection
The runner-up τ = −0.5, μ = 0.6 is 0.00001 below the selected configuration on the objective — statistically
indistinguishable. It also meets both criteria (gain +0.0396, SE 0.0046; np_class1 cost 0.009) and is much gentler on
COCONUT-reachable class 2 (rare_np_class2 −0.001 vs −0.019) but recovers less of pc_gap (0.115 vs 0.134). The pre-registered rule
picks the maximum, so the selection is τ = 0, μ = 0.8. Under the 0.7/0.3 sensitivity weighting the runner-up wins; under 0.3/0.7
the selected one does. Which is better on the test depends on the unknown COCONUT-vs-PubChem-only class-2 mix.

## Robustness checks (sensitivity only; they do not replace the rule)

- **Multiple comparisons:** 18 configurations vs off; Bonferroni two-sided 95% threshold z = 2.99; selected z = 7.33. Passes.
- **Selection bias (split-half):** molecules split by sha1(seed:audit:key) mod 2; choosing on half A picks the same configuration;
  its gain on half B is +0.035 (vs +0.040 on all). Little winner's-curse inflation.
- **Leave-top-k-out (pc_gap; dropping the k largest gains, full n kept in the denominator):** k = 1/5/10/25 → +0.117/+0.109/+0.099/+0.067.
  The top 5 molecules carry 8.8% of the gain, the top 10 17.6%; 115 molecules improve, 42 reach rank 1. Not driven by a few molecules.
- Losses are similarly diffuse: rare_np_class2 −0.019 shrinks to −0.003 only after dropping its 25 worst molecules.

## Failure modes

1. **Coverage vs ranking.** pc_gap answers in the PubChem pool (by fast key): 46 / 80 / 114 / 143 / 169 / 184 at τ = 2 / 1.5 / 1 / 0.5 / 0 / −0.5
   (38.7% at −0.5). Given the answer is in the pool, MRR is 0.28–0.36 and recall@25 0.65–0.70 at μ = 0.8, roughly flat in τ. **Lowering τ
   mainly buys coverage; ranking precision within the pool degrades only slightly.** 61% of pc_gap is not in PubChem at any τ (class-3-like).
2. **The NP threshold removes useful structures.** τ = 0 drops 15 of the 184 reachable pc_gap answers; NP bin 0 of pc_gap (NP < −0.31)
   scores 0 at τ = 0.
3. **Crowding out.** Mean top-25 composition, rare_np_class2: off 7.5 training / 17.5 COCONUT → selected 1.4 / 12.1 / 11.5 PubChem;
   np_class1: 7.6 / 17.4 → 3.4 / 10.1 / 11.6. PubChem entries take about half the list, which is where the class-1 and
   COCONUT-reachable losses come from (83 rare_np_class2 molecules lose rank, 3 gain).
4. **Pool size.** Losses on np_class1 sit in the two smaller-pool quartiles (−0.044, −0.043; larger quartiles ≈ 0); on pc_gap the gain is
   largest for small pools (+0.18 in q0 → +0.07 in q3). Larger PubChem windows dilute the analog-transfer signal.
5. **Populations.** pc_gap is 63% GNPS (MRR 0.097 selected), 20% spectraverse (0.296), 13% pluskal (0.025). The gain depends on the
   library mix, and GNPS synthetic NP analogues — likely over-represented here relative to the test — are the hardest.

## Interpretation and decision

- The pre-registered criteria are met by τ = 0, μ = 0.8. The gain is a coverage gain on class 2 outside COCONUT, paid for with
  about −0.02 on COCONUT-reachable class 2 and on in-domain class 1. The net effect on the leaderboard depends on how much of the
  hidden test is PubChem-only; the objective's 50/50 split is an assumption, not a measurement.
- **Recommendation: B-leaning A.** Integration is supported, at the selected configuration (τ = 0, μ = 0.8), which is a
  configuration of the registered experiment. Building sub003 requires a deployment step not yet tested: 12,323,075 PubChem
  structures at NP ≥ 0 (~3.2 GB of fingerprints plus SMILES) must fit the offline Kaggle bundle and the 9 h limit.
  That feasibility check comes first; no sub003 is built or submitted without approval.
- Not claimed: any leaderboard improvement.

## sub003 deployment audit (after exp10; configuration frozen at τ = 0, μ = 0.8)

No new configuration was introduced. Build: `scripts/build_pubchem_asset.py` (reads τ, μ from `results.json` and λ from sub002's settings).
Audit: `scripts/audit_pubchem_asset.py` → `submission_bundle_v3/asset_audit.json` (copied to `submissions/sub003_exp10/`).

**Asset** (measured): 12,323,075 rows = exactly the exp10 candidate rows with NP ≥ 0 (24,761,905 total; 12,438,830 excluded for NP < 0;
0 NaN NP). Same rows in the same order as the source (fast key, SMILES, mass, NP, CID). 0 nulls, 0 duplicate fast keys or CIDs,
0 disconnected SMILES, 0 all-zero fingerprints (= 0 RDKit parse failures), masses finite and sorted (156.93–1159.52 Da),
20,000 random fingerprints recomputed independently with 0 mismatches. pubchem.parquet is **981,533,228 bytes** (estimate was 1.1 GB);
fingerprint build 1,608 s with 6 workers. All file hashes equal the manifest; structure_map and coconut are byte-identical to sub002's.

**Equivalence with exp10** (`bundle_equivalence.py` → `bundle_equivalence.json`), deployment path = `load_external` on the bundle:

| Set | n | PubChem candidates (exp10 / deploy) | same identity + order | identical top-25 | identical ranks | MRR deploy = exp10 |
|---|---:|---|---:|---:|---:|---|
| e180_class1 | 500 | 395,749 / 395,749 | 500 | 500 | 500 | 0.88761 = 0.88761 |
| np_class1 | 250 | 249,690 / 249,690 | 250 | 250 | 250 | 0.80910 = 0.80910 |
| rare_np_class2 | 500 | 402,181 / 402,181 | 500 | 500 | 500 | 0.37979 = 0.37979 |
| np_class2 | 250 | 249,697 / 249,697 | 250 | 250 | 250 | 0.43374 = 0.43374 |
| pc_gap | 476 | 357,114 / 357,114 | 476 | 476 | 476 | 0.13369 = 0.13369 |

Objective 0.3829141473147613 in both (bit-identical). PubChem-off reproduces exp05/sub002 on the four v4 sets (identical MRR; candidate
level verified in the exp10 audit). Fingerprints: all 1,204,923 shared keys identical.

**One documented discrepancy (not scientific):** the strict script flag `all_identical` is false because s2 differs by at most
1.1e-16 for some candidates (e.g. 113 of 476 pc_gap molecules have at least one such candidate). Cause, verified: the Tanimoto
similarities are bit-identical; the weighted mean is a BLAS matrix product whose last-bit rounding depends on the matrix size
(exp10's windows also contained NP < 0 rows; deployment windows don't). A fixed-order sum gives 0 differences on 191,216 candidates.
Effect: no top-25 list, rank or MRR changed in 1,976 molecules. Residual risk: two hidden-test candidates within one ulp could swap order.
The code was not changed, to keep exp10 as the exact reference.

**Local submission** (`scripts/make_submission3.py --name sub003_exp10`, measured): 400/400 molecules, 10,000 guesses all parse,
0 fallback rows, 382 s, peak 3.4 GB; PubChem load 39 s, PubChem scoring 15 s.

**Simulated Kaggle run** (`scripts/simulate_kaggle_run.py`, measured): the v3 notebook source run in an isolated interpreter
(`-I -B`) with network sockets, `rdkit` imports and subprocess/os.system blocked, inputs only from a simulated `/kaggle/input`
(competition data + bundle). Status ok, **345 s wall, peak working set 3.65 GB (commit 9.9 GB), 0 temp bytes, 0.46 MB written**, inputs
byte-for-byte unchanged, RDKit never loaded, `submission.csv` **byte-identical** to the local one (sha256 447907bf…).
A first run found two harness faults (memory probe returned 0; Python wrote `__pycache__` into the inputs); both fixed and rerun.
The notebook source (`kaggle/casmi_submission_v3.py`) was run rather than the converted `.ipynb`; the conversion is the same jupytext step used for sub001/sub002.

**Estimates, not measured:** Kaggle run time ≈ 345–395 s × ~1.5 (sub002 ran 522 s on Kaggle vs 337 s locally) ≈ 9–10 min, versus the 9 h
limit; upload ≈ 1.05 GB.

## Leaderboard outcome (2026-11-19)

sub003 (this configuration) scored **0.225** on the public leaderboard, against **0.237** for sub002 (PubChem off). The validation gain
(+0.040 objective) did not transfer. The mixture-model reading in `submissions/REGISTRY.md` attributes about −0.008 to the measured costs on
class 1 and COCONUT-reachable class 2 and about 0 to PubChem-only class 2: the public test contains few PubChem-only molecules that this ranker
can place, or pc_gap (63% GNPS synthetic analogues) is not representative of them. The pre-registered decision was applied correctly; its
weakness was the assumed 50/50 split between COCONUT-reachable and PubChem-only class 2, which the leaderboard now contradicts.
The difference is within single-submission noise, so the conclusion is "no detectable benefit", not a demonstrated loss.

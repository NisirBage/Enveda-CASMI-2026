# CASMI 2026 — final model selection and closure audit

Audit date 2026-11-26, at commit `cdeb0d8` (working tree clean). Local only: no new experiment, tuning, submission, upload or network
access. **No inconsistency was found**; no experiment, submission, model, coefficient or registry entry was changed.

## Executive summary
- **Primary: sub006** (sub002 candidates re-ranked by exp18's learned pairwise model). **Backup: sub005** (sub002 candidates re-ranked by
  sub002 score + 0.5 × fragment-explanation score, exp16b).
- **Leaderboard:** sub006 0.285 vs sub005 0.284. The +0.001 difference is far inside public-leaderboard noise (paired SD ≈ 0.015–0.020);
  **the two are statistically indistinguishable, and the leaderboard does not show that sub006 is better.**
- **Validation:** on fresh, family-disjoint molecules, exp18 improved over sub005 by +0.037 ± 0.014 (E3, P050) and +0.023 ± 0.014 (P070),
  and all three known-compound guards improved. The primary result is promising but modest (2.6 SE).
- **Deployment:** sub006 reproduces exp18 exactly; local, simulated-offline and Kaggle outputs are byte-identical; inference needs no
  RDKit and no network.
- The selection of sub006 as primary rests on the validation evidence, not on the leaderboard difference.

## Experiment lineage
| Step | What | Evidence | Leaderboard |
|---|---|---|---:|
| sub002 (exp05) | class-1 spectral matching + COCONUT analog transfer | | 0.237 |
| exp14–exp15 | transfer-gap diagnosis; proximity-stratified validation (P100/P070/P050) | constructed sets overstated transfer; only low-proximity strata reproduced the leaderboard | — |
| exp16 → exp16b | fragment-explanation reranking; exp16's rule failed its class-1 guard; exp16b fixed the protocol (guarded selection, fresh family-disjoint sets) | LIN_0.5: fresh E2 P050 +0.060 ± 0.015 over sub002 | — |
| sub005 (exp17) | exp16b deployed from a precomputed fragment asset | identical to exp16b on 9 sets | **0.284** |
| exp18 | pairwise logistic reranker, 11 RDKit-free features | fresh E3 P050 +0.037 ± 0.014 over sub005 | — |
| sub006 (exp19) | exp18 deployed RDKit-free | identical to exp18 on 5 sets | **0.285** |

## Validation evidence (exp18; pre-registration `config.json` sha256 `3d17b635…`, unchanged)
- **Design:** training on 3,300 masked queries (new TR2a at P050, TR2b at P070, TR1 class 1; plus exp16/exp16b sets). Fresh evaluation
  E3 (300 class-2 molecules, P050 and P070) and E4 (300 class-1 molecules). E3/E4 are family-disjoint (no Tanimoto ≥ 0.5) from every
  earlier set and from all training molecules. No held-out key appeared among neighbours or training candidates in any masked reference.
- **Selection:** L2 ∈ {0.01 … 100} by 5-fold CV grouped by molecule, subject to a class-1 guard. CV was nearly flat (class-2 MRR
  0.344–0.345 vs sub005 0.316; class-1 0.843 vs 0.822); L2 = 100 selected. The flat curve limits selection bias.
- **Results against sub005 (official-key matching):**

| Set | sub005 | sub006 model | Δ ± paired SE |
|---|---:|---:|---|
| E3 P050 (primary) | 0.310 | 0.347 | **+0.037 ± 0.014** (2.6 SE) |
| E3 P070 | 0.342 | 0.365 | +0.023 ± 0.014 (1.6 SE) |
| E4 (class 1) | 0.904 | 0.909 | +0.004 ± 0.009 |
| np_class1 (timsTOF guard) | 0.823 | 0.855 | +0.032 ± 0.013 |
| e180_class1 (timsTOF guard) | 0.904 | 0.907 | +0.004 ± 0.005 |

The pre-registered decision rule was met. The primary result is modest; P070 alone is not significant.

## Leaderboard evidence
| Submission | Public LB | vs sub002 |
|---|---:|---|
| sub002 | 0.237 | — |
| sub003 (PubChem) | 0.225 | tied (−0.012) |
| sub004 (generation) | 0.235 | tied (−0.002) |
| sub005 (fragment rule) | 0.284 | **+0.047 (≈ 2–3 SD; direction confirmed)** |
| sub006 (learned reranker) | 0.285 | +0.048; **vs sub005: +0.001, statistically indistinguishable** |

The expected sub006 gain over sub005 (≈ +0.02 to +0.03) is about 1–1.5 SD above the observed +0.001: the public split can neither confirm
nor rule out a step of that size.

## Deployment verification
| Check | sub005 | sub006 |
|---|---|---|
| Model / rule source | exp16b LIN_0.5 (`sub005_settings.json`, b = 0.5) | exp18 `model.json`, sha256 `a388e9ab…` — identical in exp18, bundle v6, Kaggle upload folder and sub006's asset manifest; L2 100 and all 11 coefficients equal `results.json` |
| Equivalence with the experiment | exp17: identical on 9 sets (fragments, scores, top-25, ranks, official MRR) | exp19: identical on 5 sets (feature matrices, model and sub005 ranks, official MRR) |
| Bundle files vs recorded manifest | all 6 match | all 7 match |
| Fragment asset (`fragments_v1`) vs manifest | both files match | same asset |
| `submission.csv` = manifest = Kaggle output | `b4b14ef8…` (all three equal) | `8cc705e2…` (all three equal) |
| Offline simulation (RDKit, network, subprocess blocked) | ok, 418 s, 2.97 GB, inputs unchanged, RDKit not loaded | ok, 582 s, 2.20 GB, inputs unchanged, RDKit not loaded |
| Kaggle run | ~435 s | ~364 s |
| Code provenance | manifest records `dcba7bd` (dirty); code committed in `cfb5ea8` | manifest records `fe9ffb9` (dirty); code committed in `9c937a3` |

The "dirty" flags are documented in each `PROVENANCE.md`: the inference code ran before it was committed and was committed with the
submission; the committed code reproduces the outputs byte for byte (equivalence and simulation above).

## Limitations
1. **Domain:** the fresh evaluation sets (E2, E3, E4) use public-library (non-timsTOF) spectra; the hidden test is timsTOF. Only the guard
   np_class1 is timsTOF natural products, and it has been reused as a guard across several experiments (not fresh).
2. **Effect size:** exp18's primary gain is 2.6 SE from one fresh set; P070 alone is not significant.
3. **Leaderboard resolution:** with a public split of unknown size (likely 100–200 molecules) and paired SD ≈ 0.015–0.020, only steps of
   about +0.04 or more can be confirmed. The private leaderboard may order sub005 and sub006 differently.
4. **Coverage ceiling:** both systems rank only training and COCONUT candidates within 10 ppm. Molecules in no database (class 3, estimated
   to be a large share of the test) still score 0.
5. **Labels and matching:** training labels used fast keys (tautomer matches ~3% missed); evaluation used the official key for
   same-composition top-25 candidates, which is exact for MRR@25.
6. **Model simplicity:** fragmentation is bond-cut based (≤ 2 cuts, ±2 H shifts, protonated/deprotonated ions only); the model is linear in
   11 features.
7. **Class-share estimates** behind every leaderboard expectation are model outputs from four or five public scores, not measurements.

## Final model selection and rationale
- **Primary: sub006.** It is tied with sub005 on the public leaderboard, and has the stronger pre-registered validation evidence: fresh
  low-proximity gain over sub005 (+0.037 ± 0.014), improvements on all known-compound guards (including +0.032 on timsTOF NP examples),
  and verified, byte-identical deployment.
- **Backup: sub005.** Statistically indistinguishable on the leaderboard (0.284), simpler (one fixed rule, no learned coefficients), and
  the system whose gain over sub002 was directly confirmed by the leaderboard.
- **Not claimed:** that sub006 outperforms sub005 on the leaderboard. The +0.001 difference is not a demonstrated improvement.

## Reproducibility
From a clean checkout with the raw competition data and the recorded external sources (COCONUT 2026-11; RDKit 2026.03.3; Python 3.13.7;
pyarrow 26.0.1), in order:
```
python scripts/build_submission_assets.py          # sub002 assets (structure_map, coconut)
python scripts/build_fragment_asset.py --workers 4  # fragments_v1 (exp17)
python scripts/build_sub005_bundle.py
python scripts/make_submission5.py --name <new name>     # sub005; expected sha256 b4b14ef8...
python scripts/build_sub006_bundle.py
python scripts/make_submission6.py --name <new name>     # sub006; expected sha256 8cc705e2...
python experiments/exp17/equivalence.py --official   # sub005 vs exp16b
python experiments/exp19/equivalence.py --official   # sub006 vs exp18
python scripts/build_kaggle_bundle.py --user <kaggle-user> --system v5|v6
python scripts/simulate_kaggle_run.py --notebook kaggle/casmi_submission_v6.py --input <dir> --working <empty dir> --report <json>
```
Submission folders are never overwritten, so reproductions need new names. The existing bundles and fragment asset currently match
their manifests (verified in this audit).

## Outstanding risks
- Private-leaderboard ordering of sub005 vs sub006 is uncertain.
- The hidden test's chemistry and class mix are unknown; the validation sets are proxies (non-timsTOF, public libraries).
- Large unreached share (class 3) is not addressed by either system.
- Kaggle runtime is far below the 9 h limit (about 6–7 minutes), but depends on the competition environment's disk speed, which earlier
  varied (sub004's generated-candidate step ran much slower on Kaggle than locally).

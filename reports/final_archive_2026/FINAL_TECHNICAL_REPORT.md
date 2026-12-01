# Final technical report — CASMI 2026 molecular identification

All numbers are copied from the source reports named in each section (`experiments/exp*/README.md`, `experiments/REGISTRY.md`,
`submissions/REGISTRY.md`). Labels used: **[pre-registered]** = result under a configuration fixed before scoring;
**[post hoc]** = analysis added after seeing results; **[fresh]** = evaluation molecules never used by the method being judged;
**[guard, reused]** = a set used repeatedly across experiments as a safety check; **[LB]** = public leaderboard observation;
**[inference]** = interpretation, not a measurement. MRR is the official MRR@25 unless stated. "± x" is a paired standard error over molecules.

## 1. Executive summary
Starting from a spectral-library + COCONUT system (sub002, LB 0.237), adding candidates (PubChem, generated analogues) passed validation
but did not move the leaderboard. A proximity-stratified diagnosis showed the validation sets were dominated by answers with close
training relatives, where those additions work, while the leaderboard behaved like a low-proximity population. Reranking the existing
candidate pool with a neighbour-independent in-silico fragmentation signal (sub005) raised the public score to 0.284; a learned
reranker on fragment features (sub006) improved fresh validation further (+0.037 ± 0.014 over sub005) and scored 0.285, a tie.
Final selection: sub006 primary, sub005 backup.

## 2. Problem formulation
Input per test molecule: 1–n timsTOF MS/MS spectra with precursor m/z, adduct and ionization mode. Output: ≤ 25 ranked SMILES. Metric:
MRR@25 with official canonicalization (stereo removed, tautomer canonicalized, InChIKey first block; RDKit 2026.03.3). Novelty classes:
(1) public spectra exist, (2) in a structure database only, (3) in neither (`reports/phase0_reconnaissance.md`). Training data: about
2.54M reference spectra (`data/raw/train.parquet`). The local `test.parquet` is a 400-molecule placeholder built from enveda-180
training examples and is a format check only (`experiments/exp14/README.md`).

## 3. Baseline and sub002
- Candidate stage: training structures within 10 ppm of the estimated neutral mass (exp01; mass rank 0.421 vs random 0.332 on np_class1).
- Class-1 ranking: entropy similarity, mean-of-max over a molecule's spectra (exp02: np_class1 0.914, e180_class1 0.899) → sub001, LB 0.144.
- Class-2 candidates: COCONUT 2026-11 within 10 ppm (exp03: np_class2 coverage 0.996).
- Class-2 ranking: analog transfer, s2 = weighted Tanimoto of the candidate to the top-10 spectral neighbours (exp04/exp04b:
  rare_np_class2 0.400; a COCONUT-popularity prior was shown to be a selection artefact).
- Merge: training candidates score s1, COCONUT candidates λ·s2, λ = 1.5 (exp05, grid edge): e180 0.891, np_class1 0.830,
  rare_np_class2 0.399, np_class2 0.448 → **sub002, LB 0.237** [LB].

## 4. Candidate expansion: exp10 and exp12
- **exp10** [pre-registered]: PubChem candidates (exp07–exp09: 24.8M distinct keys at NP ≥ −0.5) added to sub002, grid over NP threshold
  τ and weight μ; new query set `pc_gap` (class 2 outside COCONUT). Selected τ = 0, μ = 0.8: objective +0.040 ± 0.0054; pc_gap
  0.014 → 0.134; rare_np_class2 −0.019; np_class1 −0.021. Decision rule met. Deployed as **sub003: LB 0.225** [LB] — no gain.
- **exp11** [pre-registered + post hoc]: 43–60% of the public LB unreached by any system [inference, mixture model]; 44% of class-3
  analogues within a 4-atom edit of a top-10 neighbour (91% GNPS); test-domain np_class2 [post hoc]: 32%.
- **exp12** [pre-registered]: single-edit generation (26 reaction rules) from top-10 neighbours; new set np_class3 (answer removed from
  COCONUT). μ_g = 1.0 (grid edge): objective +0.048 ± 0.009; np_class3 0 → 0.113 (17.6% reachable); np_class1 and np_class2 −0.017;
  rare_np_class2 −0.043. Decision rule met. Deployed (exp13, identical to exp12 on 6 sets) as **sub004: LB 0.235** [LB] — no gain.

## 5. Transfer-gap diagnosis: exp14 and exp15
- **exp14** [pre-registered; `supplement.py` post hoc]: sub002/sub003/sub004 are tied on the LB (|z| ≤ 0.9 with paired SD 0.014–0.022 for a
  public split of 100–200 molecules), but the validation-predicted gains of sub003 and sub004 were 2–10 SD above what was observed.
  Generation and PubChem gains sit in answers with a training relative at Tanimoto ≥ 0.7, which 69–88% of every stand-in set had.
  Transfer factors needed to match the LB: sub004 6–16%, sub003 ≈ 0. Mixture shares [inference]: class 1 ≈ 0.16, COCONUT class 2 ≈ 0.22–0.27
  (feasible 0.17–0.37); class-3 share not identifiable.
- **exp15** [pre-registered; LB check post hoc]: timsTOF populations A (250 Enveda NP examples) and B (217 enveda-180 molecules) with
  proximity variants P100 (only the answer removed from the reference), P070, P050 (every training structure with Tanimoto ≥ 0.7 / ≥ 0.5
  to the answer also removed). Run history and recovery: `experiments/exp15/RECOVERY.md` (all leakage and proximity invariants pass).
  Population A results:

| Set | P100 | P070 | P050 |
|---|---:|---:|---:|
| sub002, answer in COCONUT (C2) | 0.448 | 0.370 | 0.268 |
| sub004 gain, answer in no database (C3) | +0.113 | +0.030 | 0.000 |
| sub003 change, C2 | −0.014 | −0.022 | −0.031 |
| sub004 change, C2 | −0.018 | −0.014 | −0.005 |

  Population B: generation 0 at every level; PubChem +0.031 to +0.037 on C2. Pre-registered predictions: H_prox (generation) and H_class2
  supported; the sub003 part of H_prox was mis-specified (C3 removes the answer from PubChem too). Post hoc: predicted LB differences
  under a P050 profile (sub003 −0.011, sub004 −0.004) match the observed (−0.012, −0.002); a P100 profile is inconsistent for sub004
  (z −3.3) [post hoc; inference]. Consequence: P050/P070 strata became the primary evidence for class-2 decisions.

## 6. Fragment-explanation reranking: exp16 and exp16b
- Fragment score (`src/casmi/fragments.py`): fragments from cutting ≤ 2 bonds (acyclic bonds; pairs of acyclic bonds or of bonds in the
  same ring), ions M ± k·H ± proton (k = −2…2), peaks matched within 0.01 Da; score = sqrt-intensity-weighted share of explained peaks.
- **exp16** [pre-registered]: 7 rules (sub002 score, rank blends, linear blends) selected on a P050 tuning set T. Selected RANK_0.5:
  population A P050 +0.064 ± 0.017, P070 +0.031, but np_class1 −0.248 and e180 −0.074 → **decision rule not met**. Cause: the tuning objective
  had no class-1 guard. Post hoc, LIN_0.5 would have passed but could not be adopted from that run.
- **exp16b** [pre-registered]: same rules; selection restricted to rules losing ≤ 0.01 on a class-1 tuning guard G1; fresh evaluation E2
  (class 2, family-disjoint from T) and E1 (class 1). Selected **LIN_0.5** (sub002 score + 0.5 × fragment score):
  **E2 P050 +0.060 ± 0.015** [fresh], P070 +0.040 ± 0.014 [fresh]; E1 +0.002 [fresh]; np_class1 −0.007, e180 +0.013 [guard, reused].
  Decision rule met. Fresh sets use public-library (non-timsTOF) spectra.

## 7. sub005 deployment and evaluation
- exp17: fragment masses precomputed offline for all 753,506 candidate structures (`data/processed/fragments_v1`, 196 MB; integer
  encoding asserted exact); RDKit-free reranker `src/casmi/fragrank.py`. Identical to exp16b on 9 sets (fragment arrays, scores, top-25,
  ranks, official MRR).
- Local, simulated-offline and Kaggle outputs byte-identical (sha256 `b4b14ef8…`). **sub005: LB 0.284** [LB], +0.047 over sub002 —
  larger than the predicted +0.01–0.015; the direction is supported (≈ 2–3 paired SD), the size is uncertain [inference].

## 8. Learned reranker: exp18 [pre-registered]
- Features (`src/casmi/rerank_features.py`): sub002 score, candidate type, |ppm|, five fragment-explanation variants (sqrt-weighted,
  count, intensity-weighted, no H shift, top-5 peaks), log(1 + number of fragments), within-query rank percentiles of the base and
  fragment scores. Model: pairwise logistic regression without intercept on standardized differences, L2 penalty, Newton's method.
- Training: 3,300 masked queries (new TR2a at P050, TR2b at P070, TR1 class 1; plus T, E2 P050/P070, G1, E1), 3,177 with the answer in
  the pool (fast-key labels). L2 chosen by 5-fold CV grouped by molecule with a class-1 guard; CV nearly flat (class-2 0.344–0.345 vs
  sub005 0.316); L2 = 100.
- Evaluation [fresh]: E3 (300 class-2 molecules, P050 and P070) and E4 (300 class-1), family-disjoint from all earlier sets and all
  training molecules. Against sub005: **E3 P050 +0.037 ± 0.014** (rank-1 59 → 73), E3 P070 +0.023 ± 0.014, E4 +0.004 ± 0.009;
  [guard, reused] np_class1 +0.032 ± 0.013, e180 +0.004 ± 0.005. Decision rule met (2.6 SE).

## 9. sub006 deployment and exp19 equivalence
- `src/casmi/learnrank.py` scores the same features with `rerank_model.json` (= `experiments/exp18/model.json`, sha256 `a388e9ab…`).
- exp19: identical to exp18 on 5 sets, 1,650 queries (feature matrices, model ranks, sub005 ranks, official MRR).
- Local, simulated-offline (RDKit, network and subprocess blocked) and Kaggle outputs byte-identical (sha256 `8cc705e2…`).
  **sub006: LB 0.285** [LB].

## 10. Final comparison and selection
| | sub005 | sub006 |
|---|---|---|
| Fresh validation | E2 P050 +0.060 over sub002 (exp16b) | E3 P050 +0.037 over sub005 (exp18) |
| Public LB | 0.284 | 0.285 (+0.001, not distinguishable) |
| Complexity | fixed rule, b = 0.5 | 11 coefficients |
Primary sub006 (validation evidence), backup sub005 (simpler; leaderboard-confirmed gain over sub002). See `FINAL_DECISION.md`.

## 11. Reproducibility and provenance
See `REPRODUCIBILITY.md` and `ARTIFACT_MANIFEST.md`. All 49 hash comparisons between recorded manifests and the actual files match (this
archive). Both submission manifests record a dirty working tree (`dcba7bd`, `fe9ffb9`); the code was committed afterwards (`cfb5ea8`,
`9c937a3`) and reproduces the outputs byte for byte (exp17, exp19, simulations).

## 12. Limitations and threats to validity
See `LIMITATIONS_AND_OPEN_QUESTIONS.md`. Most consequential: non-timsTOF fresh evaluation; single fresh set for exp18's primary
result; leaderboard resolution; no class-3 solution; mixture-model shares are inferences.

## 13. Future research directions [inference; not started]
- A fresh timsTOF natural-product evaluation set if new data become available (none exists in the training data).
- Stronger structure–spectrum scoring for isomers (median 34 same-composition candidates per query at P050 in E2).
- Candidate generation that does not depend on close relatives, for class 3.
- Any change judged on P050/P070 strata with guarded selection, and the leaderboard used only for single pre-specified confirmations.

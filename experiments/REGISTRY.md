# Experiment registry

Never edit a finished experiment's config or results. Changes go into a new experiment that names its parent.
The metric is the official MRR@25 (ported scorer, RDKit 2026.03.3). Splits are `splits_v1` unless stated.

| ID | Parent | What | np_class1 | e180_class1 | p1_random | p1_nplike | p2_nplike | Status / decision |
|---|---|---|---:|---:|---:|---:|---:|---|
| exp02 | exp01b | Mass window 10 ppm + **entropy similarity, mean-of-max** | **0.914** | **0.899** | (0) | (0) | (0) | **Retain: current best class-1 ranker** |
| exp02 | exp01b | cosine, mean-of-max | 0.912 | 0.894 | | | | Tied with entropy |
| exp02 | exp01b | entropy, max | 0.905 | 0.876 | | | | Worse than mean-of-max |
| exp02 | exp01b | entropy + popularity (RRF k=60) | 0.909 | 0.654 | | | | Reject |
| exp02 | exp01b | popularity on e180_class1 | | 0.236 | | | | Confirms exp01b's 0.867 was a selection artefact |

Coverage only (no ranking), splits_v3:

| ID | What | np_class2 coverage @10 ppm | p* sets | Status / decision |
|---|---|---:|---:|---|
| exp03 | COCONUT 2026-11 candidate pool (median 75.5 entries) | **0.996** (train pool: 0) | 0.000 | Adopt COCONUT for class 2. Ranking is now the bottleneck |

Class-2 ranking on np_class2 (splits_v3; COCONUT candidates, median 40 distinct):

| ID | Ranker | np_class2 MRR@25 | Status / decision |
|---|---|---:|---|
| exp04 | random / mass | 0.142 / 0.185 | Floors |
| exp04 | COCONUT prior (entries per structure) | 0.551 | Likely inflated by common-compound selection. Needs a less biased set |
| exp04 | analog transfer, max(s × Tanimoto) over 10 spectral neighbours | 0.509 | Retain. Strong when neighbours are close analogues (0.72 at Tanimoto ≥ 0.7) |

Same rankers on rare natural products (splits_v4 `rare_np_class2`, non-timsTOF queries):

| ID | Ranker | rare_np_class2 MRR@25 | np_class2 (exp04) | Status / decision |
|---|---|---:|---:|---|
| exp04b | COCONUT prior | 0.257 | 0.551 | **Selection artefact confirmed.** Don't weight it on np_class2 |
| exp04b | **analog_wmean** | **0.400** | 0.498 | **Current class-2 ranker** (+0.138 ± 0.018 over the prior) |

Merged system (sub002), splits_v4:

| ID | λ | e180_class1 | np_class1 | rare_np_class2 | np_class2 | Status / decision |
|---|---:|---:|---:|---:|---:|---|
| exp05 | 0 (class-1 only) | 0.899 | 0.910 | 0.129 | 0.080 | Baseline |
| exp05 | **1.5** (grid edge) | 0.891 | 0.830 | **0.399** | **0.448** | **sub002.** Re-check λ beyond the grid (exp05b) |

Candidate-source coverage:

| ID | What | Result | Status / decision |
|---|---|---|---|
| exp06 | PubChemLite v3.3.0 on COCONUT's gap (5,263 rare NP-like structures not in COCONUT) | covers **3.9%** | **Reject.** Gap is GNPS/spectraverse synthetic NP analogues; check whether they're in PubChem at all |
| exp06b | PubChem same-connectivity lookup of 200 sampled gap structures | **43.9%** found (CI 37–51%); GNPS 27%, spectraverse 72% | Both partial: full PubChem → ~67% coverage of rare NPs; the remaining ~33% need candidate generation |
| exp07 | Full PubChem stages 1–2 (mass 156.5–1159.5 Da ±20 ppm, CHNOPS+halogens, uncharged, single component) | 124.9M → **105.5M** structures; RDKit stage 3 est. 10.9–14.1 h; NP ≥ 1.0 keeps 4.0M but only 48% of COCONUT | Stopped at the decision gate (over 10 h). Threshold to be chosen by downstream MRR |
| exp08 | Formula-only prefilter calibrated on COCONUT (q = 99.9) | keeps 99.36% of COCONUT holdout and 87/87 gap structures, but **88.2%** of PubChem (93.1M) → 9.6–12.5 h | Hypothesis rejected (still over 10 h). Keep the prefilter. Two-pass stage 3 (InChIKey only above a permissive NP threshold) → 7.8–9.8 h conservative |
| exp09 | Full PubChem stage 3, two-pass (keys for NP ≥ −0.5) | 93.1M scored in 5.0 h (6 workers); **24.8M distinct keys**; 87/87 gap structures pass NP, 84/87 match by fast key (3 tautomer mismatches) | Pool built. **Not yet ranked**; choose NP threshold by downstream MRR before any sub003 |
| exp10 | PubChem candidates on sub002 (splits_v5 + new `pc_gap`), grid NP τ × μ, pre-registered objective | Selected τ = 0, μ = 0.8: objective +0.040 (SE 0.0054); pc_gap 0.014 → 0.134; rare_np_class2 −0.019; np_class1 −0.021; independently audited (0 mismatches) | **Decision rule met; public LB 0.225 vs sub002 0.237 — no transfer.** See exp10 README "Leaderboard outcome" |
| exp11 | Class-3 diagnostic: LB mixture + answer-to-neighbour structural distance | 43–60% of public LB unreached; class-3 analogues: 44% within a 4-atom edit of a top-10 neighbour (91% GNPS); test-domain np_class2 (post-hoc): 32% | Rule says build; external validity marginal. Next: generator prototype judged on a test-domain class-3 set |
| exp12 | Single-edit generation from top-10 neighbours (26 rules) on sub002; new test-domain np_class3 | μ_g = 1.0 (grid edge): objective +0.048 ± 0.009; np_class3 0 → 0.113 (17.6% reachable); np_class1/np_class2 −0.017; rare_np_class2 (check) −0.043 | **Decision rule met; public LB 0.235 (sub004) vs sub002 0.237 — no detectable transfer.** See submissions/REGISTRY.md |
| exp13 | sub004 deployment: exp12 generation precomputed offline (247 MB asset), RDKit-free inference | Identical to exp12 at every stage on 6 sets (candidates, scores, top-25, ranks, official MRR, objective) | Deployment verified locally; nothing uploaded |
| exp14 | Transfer-gap diagnostic (H1 query domain, H2 family density, H3 mixture, H4 noise) | sub002/3/4 tied on LB (|z| <= 0.9) but predicted gains are 2-10 SD above observed; gains sit in answers with a training relative >= 0.7 (69-88% of all stand-ins); transfer factor sub004 6-16%, sub003 ~0 | Next: family-held-out timsTOF sets stratified by proximity (proposal, needs approval) |
| exp15 | Proximity-stratified timsTOF validation (NP examples + enveda-180; relatives >= 0.7 / >= 0.5 held out) | Generation class-3 MRR 0.113 -> 0.030 -> 0 as relatives are removed (0 for drug-like); sub002 COCONUT ranking 0.448 -> 0.370 -> 0.268; only the low-proximity profiles reproduce the LB (post hoc) | Use P050/P070 strata as primary class-2/3 evidence; sub002 stays primary |
| exp16 | MetFrag-style fragment-explanation score blended with sub002 (rank and linear rules), selected on a P050 NP tuning set | Selected RANK_0.5: A P050 +0.064 +- 0.017, P070 +0.031, but np_class1 -0.248, e180 -0.074 | **Decision rule not met** (tuning objective lacked a class-1 guard). Post hoc, LIN_0.5 looks safe; needs a new pre-registration with fresh evaluation |
| exp16b | exp16 rules, class-1-guarded selection (G1) and fresh family-disjoint evaluation (E2, E1) | Selected LIN_0.5: E2 P050 +0.060 +- 0.015, P070 +0.040; E1 +0.002, np_class1 -0.007, e180 +0.013 | **Decision rule met; sub005 public LB 0.284 vs sub002 0.237 (+0.047, confirmed in direction; larger than the +0.01 predicted).** |
| exp17 | sub005 deployment: exp16b fragments precomputed for 753,506 structures (196 MB), RDKit-free reranking | Identical to exp16b at every stage on 9 sets (fragments, scores, top-25, ranks, official MRR) | Deployment verified locally; nothing uploaded |
| exp18 | Pairwise logistic reranker on 11 RDKit-free features (sub002 score, ppm, 5 fragment-explanation variants, fragment count, rank percentiles), trained on 3,300 masked queries | vs sub005 on fresh E3: P050 +0.037 +- 0.014, P070 +0.023; class-1 guards all improve (E4 +0.004, np_class1 +0.032, e180 +0.004) | **Decision rule met (2.6 SE); sub006 public LB 0.285 vs sub005 0.284 - no detectable difference.** |
| exp19 | sub006 deployment: exp18 reranker, RDKit-free | Identical to exp18 on 5 sets (features, ranks, official MRR) | Deployment verified locally; nothing uploaded |
| exp20 | PubChem NP >= 1 candidates (2.32M) + exp18-style pairwise reranker retrained on 12 features (adds is_pubchem), 5,400 masked queries; fresh family-disjoint E5 (PubChem-only), E6 (COCONUT), E7 (class 1) | vs sub006: E5 P050 +0.249 +- 0.022 (rank 1: 3 -> 57); E6 P050 -0.0103, P070 -0.007; E7 -0.003, np_class1 -0.001, e180 -0.001 | **Decision rule not met** (E6 P050 loss 0.01025 > 0.01 limit). The user then chose an exploratory leaderboard probe (sub007), read per `experiments/exp20/PROBE_PROTOCOL.md`. |
| exp21 | sub007 deployment: exp20 PubChem + 12-feature reranker, RDKit-free (PubChem fragment asset of 2.32M structures) | Identical to exp20 on 7 sets (PubChem candidates, features, ranks, official MRR); offline simulation byte-identical | Probe submitted: **sub007 public LB 0.284 vs sub006 0.285 (Δ −0.001)**, middle row of the protocol; final selection sub006 + sub007 |
| exp22 | Spectrum→Morgan-FP numpy MLP (2918→1024→1024→2048, 8 epochs, 1.81M spectra, leakage-blocked) + 3 FP features in the exp18 pairwise reranker (14 features, L2 1000); fresh E8 (451 COCONUT, all remaining fresh pool), E9 (300 class 1) | vs sub006: E8 P050 +0.0073 ± 0.0037 (z 1.98); E8 P070 +0.0099 ± 0.0038; E9 −0.001, np_class1 +0.001, e180 −0.001; FP monitor Tanimoto 0.265 | **Decision rule not met** (E8 P050 gain not > 2 SE, narrowly). No submission built |
| exp23 | exp22 FP model trained on to epoch 20 (epoch 19 selected, monitor BCE 0.06717 vs 0.06744); same reranker and sets; second look at E8 with a 2.5 SE bar | vs sub006: E8 P050 +0.0051 ± 0.0040 (z 1.29); E8 P070 +0.0098 ± 0.0041; E9 −0.001, np_class1 +0.003, e180 +0.000 | **Decision rule not met.** No submission. Fingerprint line on E8 closed, as pre-registered |
| exp24 | sub008 deployment: exp23 system (fingerprint MLP + 14-feature reranker), RDKit-free; bundle v8 | Identical to exp23 on 5 sets (fingerprint predictions, features, ranks, MRR); offline simulation and Kaggle run byte-identical | Exploratory leaderboard probe under `experiments/exp24/PROBE_PROTOCOL.md`; result pending |
| exp25 | GPU-trained (Rachel L40) fingerprint MLPs V1 [1024²] / V2 [4096²] / V3 [4096³] in the 14-feature reranker; reranker training + E8; fresh E10 (2,000 COCONUT, NP ≥ 0) reserved for the chosen variant | Monitor BCE 0.0675 / 0.0661 / 0.0650 (exp23 0.0672). CV vs sub006: class 2 +0.015 to +0.018, class 1 −0.014 to −0.016 for every variant and L2 | **Null: no variant qualifies** (class-1 CV loss > 0.01). E10 not evaluated. No submission. Diagnostic (training-set CV only): the class-1 drop comes from adding E8 to reranker training (a class-prior shift: is_coconut weight −0.21 → ~0), not from the larger models. Without E8, V2/V3 are +0.001–0.002 class-2 CV over exp23 |
| exp26 | exp25's V1–V3 reused; arm A: reranker without E8 (class-1 prior kept); arm B: with E8 (shifted prior), judged by the stated class mix 0.16/0.25; 2.24 SE; E10 one-time | CV (training sets): both arms V3_deep; A L2 1000 (c1 −0.003, c2 +0.009, mixture +0.0018); B L2 1 (mixture +0.0017) | E10 (one-time): **A: E10 P050 +0.0220 ± 0.0031 (z 7.2)**, P070 +0.0207, E9 −0.006, np_class1 −0.009, e180 +0.016; B: P050 +0.0252 but class-1 pooled −0.009 (E9 −0.028, np_class1 −0.038); mixture A +0.0061 vs B +0.0048 | **Rule met; arm A chosen** (B also met but not better on the mixture). Submission candidate: deployment pending |
| exp27 | sub009 deployment of exp26 arm A: V3_deep fingerprint MLP (numpy, RDKit-free) + arm-A 14-feature reranker; bundle v9 | Identical to exp26 on 5,050 queries (features, ranks, MRR); offline Kaggle simulation 400 s, byte-identical | sub009 uploaded; Kaggle run (461 s) byte-identical; public LB **0.305** (sub006 0.285, Δ +0.020) |
| exp28 | Gated reranker (per-query switch between exp26 arms A and B): feasibility only | 304 fresh family-disjoint COCONUT molecules remain after E10, none blocked from V3's fingerprint training; best-case gain (+0.003) unresolvable at that size | **Not run** (user decision). Development closed; final pair sub009 + sub006 |
| exp29 | Literature (JESTR-style): contrastive spectrum-molecule embedding (Rachel L40; spectrum tower from V3, molecule MLP on Morgan bits; epoch 1 by monitor loss) → c_cos + pct_ccos on top of sub009's 14 features (L2 1000); E10 second use, 3 SE bar | vs sub009: **E10 P050 +0.0310 ± 0.0053 (z 5.9)**, P070 +0.0250, np05 +0.0356; E9 +0.010, np_class1 +0.012, e180 −0.007; CV c1 +0.0075, c2 +0.013 | **Rule met.** Submission candidate sub010 (exp30) |
| exp30 | sub010 deployment of exp29: V3_deep fingerprint MLP + exp29 contrastive embedding (numpy, RDKit-free, `casmi.cerank`) + 16-feature reranker; bundle v10 | Identical to exp29 on 5,050 queries (features, ranks, MRR); offline Kaggle simulation 621 s, byte-identical | sub010 uploaded; Kaggle run (496 s) byte-identical; **public LB 0.287** (sub009 0.305; Δ −0.018, about −1 public SD). Final pair sub010 + sub009 (pre-registered) |
| exp31 | Coverage for class-3 molecules: exp12 single-edit rules seeded by the exp29 embedding over COCONUT + training structures (top 50, ≤ 100 products per query); new E11 = last 304 fresh molecules with the answer removed (strata Q100 / Q070 / Q050); V3 and C1 retrained with E11 blocked (sub010b baseline) | S0: RDKit via attached wheel works on Kaggle. S1: V3b/C1b retrained with E11 blocked (monitor as V3). **S3 gate: E11_Q070 reached 4/304 = 1.3%** (Q100 1.6%, Q050 1.0%) vs 8%; post hoc, 18% of Q070 answers are one listed edit from some pool structure, so seed retrieval (cosine, ±250 Da) is the bottleneck | **Gate not met: null. Closed 2026-12-07:** S4 not run, no sub011, mass-matched seed retrieval not tested (no fresh molecules); final pair stays sub010 + sub009 |
| exp32 | Fixed equal-weight fusion of sub009 and sub010 scores (mean of within-query z-scores), judged once on E11 (first ranking use) against sub010b; sub009b/sub010b rebuilt from exp31 V3b/C1b; replication read of sub010b vs sub009b | E11_P050 (304 mol.): fusion_b − sub010b **+0.0090 ± 0.0085 (z 1.05)**; guards held. Replication read: sub010b − sub009b +0.013 ± 0.014 on E11 (E10 +0.029). CV reproduces exp29 | **Rule not met: null.** No sub011; final pair stays sub010 + sub009; development closed |
| exp33 | PubChem documentation prior on sub010: score = z(sub010) + 0.15 · pop (pop = ln(1+substances) + ln(1+PubMed), public dataset casmi26-pubchem-popularity-prior), fixed weight from the public pipeline | E10_P050 **+0.0709 ± 0.0056 (z 12.6)**; E11_P050 (b-models) +0.077 ± 0.014; np_class1 +0.070; worst guard e180_class1 −0.0078 | **Rule met.** sub011 deployed (exp34), public LB 0.277. Pre-registered pair sub011 + sub010; **user chose sub011 + sub009** (leaderboard-informed deviation, recorded) |
| exp34 | Deployment of exp33 as sub011 (`casmi.poprank`, bundle v11, public popularity dataset attached) | Equivalence: ranks identical to exp33 on 5,050 queries; local 284 s; offline Kaggle simulation 269 s, byte-identical | Deployment only. Uploaded with the user's approval (2026-12-08); Kaggle run 550 s, output byte-identical. **sub011 public LB 0.277** (sub010 0.287, sub009 0.305) |
| exp35 | PubChem channel with the documentation prior: exp20 PubChem NP ≥ 1 candidates + pool, 17-feature reranker (sub010 16 + is_pubchem), z(score) + 0.15 · pop; V3c/C1c retrained with E5/TRPa/TRPb blocked | E5_P050 (PubChem-only) **+0.268 ± 0.022 (z 12.3)**; E6_P050 +0.000, E6_P070 +0.005, E11_P050 −0.000; class 1 within ±0.006. Without the prior: E6 −0.119 | **Rule met.** sub012 deployed (exp36), public LB 0.286. **Final pair (user): sub012 + sub009** |
| exp36 | Deployment of exp35 as sub012 (`casmi.pcpoprank`, bundle v12 + bundle v7 PubChem files + public popularity dataset) | Equivalence: ranks identical to exp35 on 2,554 queries; local 406 s; offline Kaggle simulation 493 s, byte-identical | Deployment only. Uploaded with the user's approval (2026-12-09); Kaggle output byte-identical. **sub012 public LB 0.286** (sub011 0.277, sub009 0.305) |

Table for exp01/exp01b (splits_v1; e180_class1 didn't exist yet):

| ID | Parent | What | np_class1 | p1_random | p1_nplike | p2_nplike | Status / decision |
|---|---|---|---:|---:|---:|---:|---|
| exp01 | — | Mass + adduct window 10 ppm, random rank | 0.332 | 0 | 0 | 0 | Floor |
| exp01 | — | Mass + adduct window 10 ppm, mass rank | 0.421 | 0 | 0 | 0 | Retain the 10 ppm candidate stage |
| exp01 | — | popularity rank | ~~0.922~~ | — | — | — | **Invalid: leak** (held-out rows counted) |
| exp01b | exp01 | popularity counted over the reference only | 0.867 | (0) | (0) | (0) | Retain as a feature. Inflated by np_class1's selection of common compounds |

The novel sets are 0 for any train-only candidate pool, by construction. They need an external structure DB.

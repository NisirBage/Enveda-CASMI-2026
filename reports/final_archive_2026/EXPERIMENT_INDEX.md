# Experiment and submission index (chronological)

Pre-registration status: **yes** = a `config.json` fixed the design before scoring (stated in the experiment README); **no config** =
no `config.json` in the experiment folder; **deployment** = an implementation/equivalence experiment with no scientific decision.
Values are copied from `experiments/REGISTRY.md` and the experiment READMEs; `NOT RECORDED` marks values not present there.
Paths: `experiments/<id>/README.md` unless stated.

| ID | Purpose | Pre-registration | Main methodological change | Evaluation population | Primary result | Decision / consequence |
|---|---|---|---|---|---|---|
| exp01 | candidate stage and floors | yes | 10 ppm mass + adduct window | np_class1, p1_*, p2_* (splits_v1) | mass rank 0.421; random 0.332; popularity 0.922 **invalid (leak)** | keep 10 ppm window |
| exp01b | leak-free popularity | config present; pre-registration NOT RECORDED in README | popularity counted on reference only | np_class1 | 0.867 (selection artefact) | feature only |
| exp02 | class-1 spectral ranking | yes | entropy similarity, mean-of-max | np_class1, e180_class1 | 0.914 / 0.899 | → **sub001 (LB 0.144)** |
| exp03 | class-2 candidate source | yes | COCONUT 2026-11 pool | np_class2 (splits_v3) | coverage 0.996 | adopt COCONUT |
| exp04 | class-2 ranking | yes | analog transfer vs prior | np_class2 | analog 0.509; prior 0.551 (inflated) | retain analog transfer |
| exp04b | rare-NP check | config present; pre-registration NOT RECORDED in README | rare_np_class2 set | rare_np_class2 | analog_wmean 0.400; prior 0.257 | prior is an artefact |
| exp05 | merged system | yes | λ grid | e180, np_class1, rare_np_class2, np_class2 (v4) | λ = 1.5: 0.891 / 0.830 / 0.399 / 0.448 | → **sub002 (LB 0.237)** |
| exp06 | PubChemLite coverage | yes | external DB check | rare gap (5,263) | 3.9% | reject |
| exp06b | PubChem coverage sample | no config (README states pre-registered band) | PUG-REST lookup of 200 | rare gap sample | 43.9% found | consider full PubChem |
| exp07 | PubChem stages 1–2 | no config | streaming filter | — | 124.9M → 105.5M structures | stopped at runtime gate |
| exp08 | PubChem prefilter | yes | formula prefilter | COCONUT holdout | keeps 99.36% of COCONUT, 88.2% of PubChem | keep prefilter |
| exp09 | PubChem stage 3 | no config | RDKit scoring, two-pass | — | 24.8M distinct keys (NP ≥ −0.5) | pool built |
| exp10 | PubChem candidates | yes | τ × μ grid; new pc_gap | e180, rare_np_class2, pc_gap (v5) | τ 0, μ 0.8: objective +0.040 ± 0.0054 | rule met → **sub003 (LB 0.225)**, no transfer |
| exp11 | class-3 diagnostic | yes (+ post-hoc np_class2) | structural distance to neighbours | pc_gap-derived C3 | 44% small edit (32% test-domain, post hoc) | prototype generation |
| exp12 | generated candidates | yes | 26 single-edit rules | np_class1/2/3, checks | μ_g 1.0: np_class3 0 → 0.113; objective +0.048 ± 0.009 | rule met → (exp13) |
| exp13 | sub004 deployment | deployment | precomputed generation asset | 6 exp12 sets | identical to exp12 | → **sub004 (LB 0.235)**, no transfer |
| exp14 | transfer-gap diagnosis | yes (+ post-hoc supplement) | H1–H4 analyses | all stand-ins + LB | predicted gains 2–10 SD above LB; sub004 transfer 6–16% | design exp15 |
| exp15 | proximity-stratified validation | yes (LB check post hoc) | P100 / P070 / P050 masking | A (250 NP, timsTOF), B (217 enveda-180) | A C2 sub002 0.448 / 0.370 / 0.268; sub004 C3 gain 0.113 / 0.030 / 0 | P050/P070 become primary evidence |
| exp16 | fragment reranking | yes | 7 rules, tuned on T (P050) | A strata, np_class1, e180 | RANK_0.5: A P050 +0.064 ± 0.017; np_class1 −0.248 | **rule not met** |
| exp16b | corrected protocol | yes | class-1-guarded selection; fresh E2/E1 | E2 (P050/P070), E1, guards | LIN_0.5: E2 P050 +0.060 ± 0.015 | rule met → (exp17) |
| exp17 | sub005 deployment | deployment | precomputed fragment asset (753,506 structures) | 9 exp16b sets | identical to exp16b | → **sub005 (LB 0.284)** |
| exp18 | learned reranker | yes | pairwise logistic, 11 features | E3 (P050/P070), E4, guards | E3 P050 +0.037 ± 0.014 vs sub005 | rule met → (exp19) |
| exp19 | sub006 deployment | deployment | RDKit-free model inference | 5 exp18 sets | identical to exp18 | → **sub006 (LB 0.285)** |

## Submissions
| Submission | System | Public LB | Folder | Kaggle notebook |
|---|---|---:|---|---|
| sub001 | exp02 | 0.144 | `submissions/sub001_exp02/` | `nisirsanangbage/casmi26-exp02-retrieval` |
| sub002 | exp05 | 0.237 | `submissions/sub002_exp05/` | `nisirsanangbage/casmi26-exp05-coconut` |
| sub003 | exp10 | 0.225 | `submissions/sub003_exp10/` | `nisirsanangbage/casmi26-exp10-pubchem` |
| sub004 | exp12 / exp13 | 0.235 | `submissions/sub004_exp12/` | `nisirsanangbage/casmi26-exp12-generated` |
| **sub005** | exp16b / exp17 | **0.284** | `submissions/sub005_exp16b/` | `nisirsanangbage/casmi26-exp16b-fragments` |
| **sub006** | exp18 / exp19 | **0.285** | `submissions/sub006_exp18/` | `nisirsanangbage/casmi26-exp18-learnrank` |

Other reports: `reports/phase0_reconnaissance.md`, `reports/m2_reference_index.md`, `reports/m3_validation_splits.md`,
`reports/FINAL_MODEL_SELECTION.md`, `experiments/exp15/RECOVERY.md`.

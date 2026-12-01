# Limitations and open questions

Severity: **high** = could change the conclusion about which system generalizes best; **medium** = limits the strength of claims;
**low** = documentation or minor effect. Scope: S = final selection, G = generalization claims, R = reproducibility.

| # | Limitation | Evidence | Consequence | Severity | Scope |
|---|---|---|---|---|---|
| 1 | Public leaderboard cannot separate sub005 and sub006; private ordering unknown | sub006 0.285 vs sub005 0.284; paired SD of an LB difference ≈ 0.015–0.020 (`experiments/exp14/README.md`, public split size unknown) | the final choice rests on validation, not the leaderboard | high | S, G |
| 2 | Fresh E2/E3/E4 sets use public-library non-timsTOF spectra | `experiments/exp16b/config.json`, `experiments/exp18/config.json` (stated in advance); the test is timsTOF | instrument/library domain shift (exp14 H1: partially supported) may change effect sizes | high | S, G |
| 3 | np_class1 (timsTOF NP) is a reused guard, not an independent test | used as a guard in exp10, exp12, exp16, exp16b, exp18 | its +0.032 for sub006 supports but does not confirm the timsTOF effect | medium | G |
| 4 | exp18's primary gain comes from one fresh set | E3 P050 +0.037 ± 0.014 (2.6 SE), 300 molecules | moderate evidence; a second fresh test was not available | medium | S, G |
| 5 | P070 improvement not significant on its own | E3 P070 +0.023 ± 0.014 (1.6 SE) | direction consistent, size uncertain | low | G |
| 6 | Class-3 (novel) molecules unsolved | exp11: 43–60% of the public LB unreached [inference]; generation (sub004) gave no LB gain; exp15: generation gain 0 at P050 | a large share of the test scores 0 for every system | high | G |
| 7 | Candidate pool and 10 ppm boundary | `src/casmi/pipeline2.py`; E2 P050: answer in pool 286/300 | answers outside the pool or the window cannot be ranked | medium | G |
| 8 | Training labels by fast key (tautomers missed) | exp09: 3 of 87 tautomer mismatches; exp18 labels by standard InChIKey14 | a few positives unlabelled during training; evaluation uses official keys (exact for MRR@25) | low | G |
| 9 | Fragmentation approximation | ≤ 2 bond cuts, ±2 H shifts, protonated/deprotonated ions, 0.01 Da (`src/casmi/fragments.py`); 134 structures have no fragments | misses rearrangements and adduct-specific fragmentation; isomer ranking remains the main error | medium | G |
| 10 | Hidden-test class shares are inferred, not measured | exp14 mixture: shares weakly identified; class-3 share not identifiable | leaderboard expectations (e.g. sub005 predicted +0.01–0.015, observed +0.047) can be off by several SD | medium | S, G |
| 11 | Provenance manifests record dirty working trees | sub005 manifest `dcba7bd` (dirty; code committed `cfb5ea8`); sub006 `fe9ffb9` (dirty; code committed `9c937a3`) | outputs are reproduced byte for byte by the committed code (exp17, exp19, simulations), so the effect is documentation only | low | R |
| 12 | Derived data are not under version control | `data/` is git-ignored; caches and bundles exist only locally | reproduction on another machine must rebuild them (hours) or receive copies | medium | R |
| 13 | Submissions registry formatting | in `submissions/REGISTRY.md`, sub001's local-check notes interrupt the table; several "Git commit" cells read "(this commit)" instead of a hash | cosmetic; commit hashes are in each `manifest.json` | low | R |

## Open questions
1. How large is the gain of either reranker on genuinely novel-family timsTOF natural products? (No fresh timsTOF NP data exist locally.)
2. Do sub005 and sub006 differ on the private leaderboard?
3. What share of the hidden test is class 3, and can any method reach it without close training relatives?
4. Would richer fragmentation (more cuts, rearrangement rules, adduct-aware ions) improve isomer discrimination at P050?

# exp15: proximity-stratified timsTOF validation — results review

**Status: done; results reviewed against the pre-registered predictions. Validation only — no submission, no weights tuned.**
Pre-registration `config.json` (sha256 `503572bf…`, unchanged). Run history, defects and recovery: `RECOVERY.md` (every leakage and
proximity invariant passes). Outputs: `results.json` (`879ec44e…`), `per_molecule.csv`, `populations.json`; post-hoc LB check:
`posthoc_lb_check.py` → `posthoc_lb_check.json`.

## Design (as pre-registered)
- **Population A** (test-domain chemistry): the 250 Enveda NP examples, queried with their own timsTOF spectra (1,183).
- **Population B** (test format, drug-like): 217 enveda-180 molecules (1,009 timsTOF spectra), NP-matched to np_class1 only where possible
  (the top four NP bins of np_class1 are empty in enveda-180; bins 4/5 gave 15/2 molecules).
- **Proximity**: P100 = only the molecule removed; P070 / P050 = the molecule and every training structure with Tanimoto ≥ 0.7 / ≥ 0.5 to it
  removed from the reference (spectra, neighbours, generation seeds, training candidates). Achieved nearest remaining relative (quartiles):

| | P100 | P070 | P050 |
|---|---|---|---|
| A (NP examples) | 0.69 / 0.78 / 0.85 | 0.61 / 0.66 / 0.69 | 0.46 / 0.48 / 0.49 |
| B (enveda-180) | 0.53 / 0.59 / 0.68 | 0.53 / 0.57 / 0.64 | 0.46 / 0.49 / 0.49 |

- **Class variants**: C2 = the answer stays in the databases; C3 = removed from COCONUT and PubChem (fast and official key).
- Database coverage at P100: A — answer in the COCONUT window 96.4%; B — 0.5% in COCONUT, 55.3% in the PubChem window (fast key).

## Results (MRR@25; Δ = paired difference vs sub002 ± SE over molecules)

| Set | sub002 | sub003 (Δ) | sub004 (Δ) |
|---|---:|---|---|
| A P100 C2 | 0.448 | 0.434 (−0.014 ± 0.008) | 0.431 (−0.018 ± 0.006) |
| A P070 C2 | 0.370 | 0.348 (−0.022 ± 0.008) | 0.356 (−0.014 ± 0.005) |
| A P050 C2 | 0.268 | 0.237 (−0.031 ± 0.006) | 0.263 (−0.005 ± 0.002) |
| **A P100 C3** | 0 | 0 | **0.113 (± 0.018)** |
| **A P070 C3** | 0 | 0 | **0.030 (± 0.010)** |
| **A P050 C3** | 0 | 0 | **0.000** |
| B P100 / P070 / P050 C2 | 0 / 0 / 0 | 0.037 / 0.037 / 0.031 (± 0.010) | 0 / 0 / 0 |
| B C3 (all) | 0 | 0 | 0 |

sub001 is 0 on every set (no training spectrum of any answer remains), as required.

## Pre-registered predictions

| Prediction | Outcome |
|---|---|
| **H_prox**, sub004: class-3 gain shrinks with proximity; < 0.02 at P050; near exp14's 0.11 at P100 (A) | **Supported.** 0.113 → 0.030 → 0.000 (A); 0 at every level for B. |
| **H_prox**, sub003: same, near exp14's 0.14 at P100 | **Mis-specified, not testable as written.** exp14's 0.14 came from np_class3 with the answer still in PubChem; exp15's C3 removes it from PubChem too, so sub003 is 0 by construction. sub003's PubChem effect is measured instead on C2 for B (+0.031 to +0.037, flat with proximity). |
| **H_class2**: sub002 (COCONUT analog transfer) degrades with proximity, P050 < P070 < P100 (A) | **Supported.** 0.448 → 0.370 → 0.268. |
| **H_class1_free**: sub001 = 0 everywhere | **Supported** (all 12 sets). |

## Post-hoc leaderboard consistency (not used for any choice)
Predicted LB differences vs sub002 if the hidden COCONUT-class-2 and unreached molecules looked like population A at a given proximity
(shares from exp14: class 1 0.16, COCONUT class 2 0.25, unreached 0.57, PubChem-only 0; class-1 costs from exp14 np_class1;
paired SD at a public split of 150):

| Profile | sub003 predicted (observed −0.012) | z | sub004 predicted (observed −0.002) | z |
|---|---:|---:|---:|---:|
| P100 (close relatives present) | −0.007 | −0.3 | **+0.057** | **−3.3** |
| P070 | −0.009 | −0.2 | +0.011 | −0.7 |
| P050 (no relative ≥ 0.5) | −0.011 | −0.1 | −0.004 | +0.1 |

The P100 profile, which is what np_class3 implicitly assumed, is inconsistent with sub004's score. The P070 and especially P050 profiles
reproduce both observed scores. This is consistent with, not proof of, a hidden test whose unreached molecules lack close relatives
in the training data; the shares are assumptions and the public split size is unknown.

## Interpretation
**Established**
1. Neighbour-edit generation only works when the answer has a close training relative: on test-domain NPs its class-3 MRR falls from
   0.113 (relatives kept) to 0.030 (none ≥ 0.7) to 0 (none ≥ 0.5). On drug-like enveda-180 molecules it is 0 at every level.
2. sub002's COCONUT ranking also depends on relatives but degrades gracefully: 0.448 → 0.370 → 0.268.
3. Both add-ons cost COCONUT-reachable molecules at every proximity level. PubChem's cost grows as relatives disappear (−0.014 → −0.031).
   Generation's cost shrinks (−0.018 → −0.005) because it produces fewer candidates.
4. PubChem (NP ≥ 0) helps drug-like molecules that only PubChem contains a little (+0.03 to +0.04), whatever the proximity.

**Plausible, not established**
- The hidden test's unreached molecules resemble the P050 or P070 strata (they lack close training relatives). That is the only proximity
  profile under which validation reproduces the leaderboard, and it explains both the sub003 and sub004 results.

**Unresolved**
- The hidden test's chemistry (NP-like or drug-like) and its class shares; population B shows the drug-like case behaves very differently
  (almost nothing in COCONUT, about half in PubChem).

## Consequences for validation and next steps (for review; nothing started)
- Use P050 / P070 strata, not "molecule removed" sets, as the primary class-2 / class-3 evidence. The sets that misled exp10 and exp12
  were all effectively P100.
- At P050, neither PubChem nor generation adds anything for test-domain molecules, and both cost something; sub002 stays the best
  available system, with sub004 tied on the leaderboard.
- The measurable lever left is ranking among database candidates when no close relative exists (sub002: 0.268 at P050 vs 0.448 at P100),
  plus class 1. Any new method should be judged on the P050 / P070 strata first.

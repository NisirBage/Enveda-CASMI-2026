# exp08: formula-only prefilter for PubChem, calibrated on COCONUT

**Status: done. The prefilter is valid (keeps 99.4% of natural products) but weak (removes only 11.8% of PubChem). The pre-registered hypothesis
of reaching stage 3 under 10 h with the prefilter alone is rejected: 9.6 h straight, 12.5 h conservative.**
A cost breakdown shows a two-pass stage 3 that gets under the gate without changing which structures are kept (see the end).

- Design (pre-registered): `config.json`. Code: `run.py`, `src/casmi/pubchem_filter.py` (`formula_features`, `passes_prefilter`; 2 new unit tests).
  Rules: `prefilter_rules.json`. Runtime 489 s (PubChem streaming 400 s). Peak RAM: see `results.json`.

## Calibration (COCONUT parents passing stages 1–2: 445,290; half A 222,530 / holdout half B 222,760)

| Per-feature quantile q | Combined retention on A |
|---:|---:|
| 99.0 | 93.27% |
| 99.5 | 96.20% |
| 99.8 | 98.47% |
| **99.9 (chosen: most restrictive with ≥ 99%)** | **99.35%** |
| 99.95 | 99.62% |
| 99.99 | 99.93% |

Chosen bounds (upper; lower where two-sided):
- **Counts:** F ≤ 1, Cl ≤ 4, Br ≤ 4, I ≤ 1, halogens ≤ 5, P ≤ 3, S ≤ 4.
- **Ratios to carbon:** N/C ≤ 0.667, O/C ≤ 1.174, P/C ≤ 0.167, S/C ≤ 0.333, heteroatoms/C ≤ 1.75.
- **Two-sided:** 0.467 ≤ H/C ≤ 2.333 and 0 ≤ DBE/C ≤ 0.933.

## Checks (reported, not used for selection)

| Set | n | Kept |
|---|---:|---:|
| COCONUT holdout B | 222,760 | **99.36%** |
| Training structures from public libraries, NP ≥ 1 | see results.json | 99.17% |
| … NP ≥ 0 | | 98.76% |
| … all (incl. non-NP) | | 93.85% |
| exp06b PubChem-found gap structures | 87 | 87 (100%) |

## PubChem

- Stage-2 survivors 105,536,722 → **93,085,627 kept (88.2%)**. Per-feature (non-exclusive) failure counts are in `results.json`.
- Stage-3 estimate on the survivors at exp07's measured 0.371 ms per structure (4 workers): **9.6 h, or 12.5 h conservative (×1.3). Still over the gate.**
- Interpretation: formula-level features barely separate natural products from PubChem's synthetic chemistry. The bounds that protect natural products
  are wide enough to keep almost all of PubChem. The prefilter is still worth keeping. It costs about 0.6% of natural products and about 1.2% of
  NP-like training structures, and it saves 12% of compute.

## Stage-3 cost breakdown (`stage3_cost_breakdown.json`; 3,000 structures from 10 random parts, single process)

| Operation | ms per structure | Share |
|---|---:|---:|
| MolFromSmiles | 0.353 | 27% |
| NP-likeness score | 0.346 | 27% |
| **InChIKey (fast key)** | **0.583** | **45%** |
| Exact mass | 0.008 | 1% |

The InChIKey is only needed for candidates that survive the eventual NP threshold. Splitting stage 3 into two passes doesn't change the result:
- **Pass A:** parse, NP score and mass on all 93.1M prefilter survivors. About 0.55 × 0.371 = 0.204 ms each, so ≈ **5.3 h (6.9 h conservative)**.
- **Pass B:** InChIKey only for NP ≥ a *permissive* storage threshold. This keeps later threshold selection open:

| Pass-B threshold | COCONUT kept (exp07) | Approx. structures | Pass B (straight / ×1.3) | **Total A + B, conservative** |
|---:|---:|---:|---|---:|
| −1.0 | 91.3% | ~48 M | 2.2 h / 2.9 h | **9.8 h** |
| −0.5 | 80.9% | ~29 M | 1.3 h / 1.7 h | **8.6 h** |
| 0.0 | 70.9% | ~14 M | 0.7 h / 0.9 h | **7.8 h** |

Structure counts assume the exp07 NP-score pass rates (measured before the prefilter) apply to the prefiltered set. That's approximate, because the prefilter removes
mostly low-NP chemistry, so these counts are likely slight *under*-estimates.

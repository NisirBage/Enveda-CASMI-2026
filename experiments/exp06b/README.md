# exp06b: are COCONUT's gap structures in PubChem at all?

**Status: done. Result: 44% (95% CI ≈ 37–51%), which is in the pre-registered "both partial" band (30–60%).**

- Population: exp06's rare_gap. These are rare natural-product-like training structures (one public library, NP score ≥ 1, test mass range) whose
  InChIKey first block isn't in COCONUT. A sample of 200 was drawn with seed 20261116 (sample SHA-1 in `results.json`).
- Lookup: PubChem PUG-REST `fastidentity/smiles` with `identity_type=same_connectivity`, which ignores stereo and isotopes. About 3 requests/s, 362 s, run 2026-11-17.
  Only public compound structures were sent. Caffeine was used as a positive control (found).
- **Correction during the run:** the first attempt used `fastidentity/inchikey`, which PUG-REST rejects (HTTP 400 for all 200).
  No result was produced from that attempt. The script was switched to SMILES connectivity search before any coverage number existed.
- 198 resolved, 2 network errors. Per-key results are in `lookups.csv`.

## Results

| | Sampled | Found in PubChem |
|---|---:|---:|
| **All** | 198 | **87 (43.9%)** |
| gnps | 128 | 26.6% |
| spectraverse | 61 | 72.1% |
| massbank / mona / pluskal / riken | 9 | 100% |

## Interpretation

1. **Full PubChem would close less than half of COCONUT's gap.** On rare NP-like structures with public spectra, coverage would go from about 41% (COCONUT)
   to about 41 + 59 × 0.44 ≈ **67%**. The remaining ~33% aren't in any database. They're mostly GNPS synthetic natural-product analogues
   (73% of GNPS gap structures aren't in PubChem). This is the kind of molecule the test calls **class 3**.
2. Full PubChem is expensive here: about 2.7 GB of downloads (the Zenodo download needed four resumes at this connection speed), hours of RDKit filtering,
   a much larger offline bundle, and bigger candidate pools that make ranking harder.
3. **Candidate generation** (enumerating likely conjugates and derivatives of the best spectral neighbours) is the only route to the class-3 share, and it
   would also reach part of the PubChem-only share. It's a research build with uncertain payoff.

This is measured on training-library structures. The hidden test's class-2/3 composition may differ.

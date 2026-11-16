# exp06: does PubChemLite close COCONUT's class-2 gap?

**Status: done. Decision: reject PubChemLite as an additional candidate source. Hypothesis rejected (gap coverage 4–6%, far below the pre-registered 30%).**

- Source: PubChemLite for Exposomics v3.3.0 (2026-09-25), CC BY 4.0, Zenodo. MD5 `3023e89b…` verified after a resumed download.
  469,602 structures, one per InChIKey first block. Stored in `data/external/pubchemlite/` (not tracked).
- Matching by InChIKey first block, with no RDKit (`config.json`). Runtime 9 s.

## Results

| Set | n | In PubChemLite | In COCONUT | In either |
|---|---:|---:|---:|---:|
| **rare_gap**: rare NP-like training structures (one public library, NP ≥ 1) not in COCONUT | 5,263 | **3.9%** | 0% | 3.9% |
| np_gap: NP ≥ 1, public libraries, not in COCONUT | 6,261 | 5.1% | 0% | 5.1% |
| np_gap_2: NP ≥ 2, not in COCONUT | 1,326 | 5.8% | 0% | 5.8% |
| all public NP-like (NP ≥ 1) | 17,102 | 32.3% | 63.4% | 65.3% |
| rare_np_class2 answers | 500 | 37.6% | 100% (by construction) | 100% |
| np_class2 answers | 250 | 97.2% | 99.6% | 100% |
| drug-like Enveda-only molecules | 180,652 | 0.1% | 0.0% | 0.1% |

Pool at 10 ppm around rare_gap masses: COCONUT median 10, PubChemLite 3, union 13 (×1.14). It's cheap, but it barely adds coverage.

## Where the gap comes from

| Library | Rare NP-like structures | Not in COCONUT |
|---|---:|---:|
| gnps | 5,313 | 3,382 (64%) |
| spectraverse | 1,934 | 1,551 (80%) |
| massbank | 465 | 162 (35%) |
| pluskal_ms2 | 502 | 80 (16%) |
| riken | 585 | 40 (7%) |

Typical examples are bile-acid conjugates (amino-acid amides, sugar esters) and esterified sugars. These look like products of combinatorial
"synthetic natural-product" libraries deposited in GNPS: natural-product *analogues* that have spectra but often no literature annotations.

## Interpretation

1. **PubChemLite is the wrong tool here.** It contains *annotated* PubChem compounds, the same well-known space COCONUT already covers. The 37.6% on
   rare_np_class2 is entirely inside COCONUT.
2. **Many gap structures may not be in PubChem at all.** If so, they behave like the test's **class 3** (novel), and no database download will reach them.
   This hasn't been measured yet. It decides between "download full PubChem" and "generate candidates".
3. A cheap way to measure it: look up a random sample (about 200) of rare_gap InChIKeys in PubChem. Its share answers whether full PubChem (~3 GB plus hours of
   filtering) is worth it.

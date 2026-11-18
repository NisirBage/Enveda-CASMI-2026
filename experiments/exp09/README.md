# exp09: full PubChem stage 3 (RDKit 2026.03.3), two-pass at NP ≥ −0.5

**Status: done. Candidate pool built; not yet evaluated for ranking. No leaderboard claim.**

- Parent: exp08 (prefilter rules `experiments/exp08/prefilter_rules.json`; key threshold −0.5 approved).
- Code: `scripts/pubchem_stage3.py` (signature `36453a6d4660`), 6 workers, resumed once after a session stop (154 → 212 parts, no part redone).
- Outputs (git-ignored): `data/external/pubchem/stage3/part-0000…0211.parquet` (2.87 GB, zstd) + per-part JSON; `stage3_manifest.json` (copied here).
- Analysis scripts: `np_distribution.py` → `np_distribution.json`; `gap87_key_check.py`.

## Verification (independent re-read of every part)

| Check | Result |
|---|---|
| Parts present, one signature | 212 / 212, `36453a6d4660` |
| Rows per part = `prefilter_kept`; non-null keys = `keys`; `rows_in` = stage-2 rows | all 212 match |
| Leftover `.tmp` files | none |
| Stage-2 in → prefilter kept | 105,536,722 → **93,085,627** (88.2%, same as exp08) |
| RDKit parse/score failures | 11,289 (0.012%) |
| NP ≥ −0.5 / keys written | 29,856,439 / 29,856,438 (one InChIKey failure) |
| Distinct fast InChIKey-14 | **24,761,905** |
| Compute | 5.02 h summed per-part wall time (0.19–0.20 ms/structure at 6 workers); peak RAM 563 MB in the parent |

## NP-likeness on the 93.1M prefilter survivors

Quantiles: 5% −2.17, 25% −1.50, median −0.95, 75% −0.29, 95% 0.83, 99% 2.08.

| NP ≥ | Structures |
|---:|---:|
| −1.0 | 48,760,104 |
| **−0.5 (keys stored)** | **29,856,439** |
| 0.0 | 15,505,759 |
| 0.5 | 7,460,379 |
| 1.0 | 3,702,057 |
| 2.0 | 1,044,259 |

## exp06b gap structures (calibration only, not a test set)

- All 87 PubChem-found gap structures have NP ≥ −0.5 (84 by having a stored key; the other 3 scored 1.50–1.64), so the threshold loses none.
- **84 / 87** official keys appear among the stored fast keys. The other 3 are present but their fast key (plain InChIKey) differs from the
  official key (tautomer-canonicalized), e.g. ZNQSXMKPTWQSLT vs YNWTZVKFWBTFFE.
  **Consequence:** as with COCONUT, any submission must compute official keys for the candidates it returns; fast keys are for
  deduplication and lookup only. Expect a few % mismatch.

## Decision / next step (needs approval)

The pool is ~25M distinct structures at NP ≥ −0.5, about 50× COCONUT. Whether it helps is unknown until it's ranked with the
established protocol (pipeline2 scoring, MRR@25) on a held-out query set, comparing NP thresholds by downstream MRR.
`rare_np_class2` stays untouched for that.

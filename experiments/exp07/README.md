# exp07: full PubChem acquisition and stage 1–2 filtering, plus the RDKit stage-3 benchmark

**Status: stages 1–2 complete and independently verified. Stage 3 (RDKit) has NOT been run. It's at the decision gate,
because the conservative estimate (14.1 h) exceeds the 10 h stop threshold.**

Code: `src/casmi/pubchem_filter.py` (rules, merge-join), `scripts/filter_pubchem.py` (streaming pipeline),
`scripts/benchmark_pubchem_stage3.py`, and `tests/test_pubchem_filter.py` (8 tests, including an end-to-end determinism run).
All 43 project tests pass. The data is in `data/external/pubchem/` (not tracked). Manifests are copied here.

## 1. Download recovery (`download_manifest.json`)

| File | Bytes (local = server Content-Length) | Official MD5 = local MD5 | Server Last-Modified |
|---|---:|---|---|
| CID-Mass.gz | 1,393,553,069 | d46dce1ff46bc2de5c2e39a401fa3015 | 2026-11-16 23:58:38 GMT |
| CID-SMILES.gz | 1,488,799,841 | 846fe3a8812b51978b8188c577804046 | 2026-11-17 00:25:13 GMT |

The previous session ended with CID-Mass **partial**: 857,719,129 bytes after 40 DNS-failure retries. CID-SMILES was complete but its
**official MD5 hadn't been fetched**. Before resuming CID-Mass by HTTP range, I confirmed that the server supports ranges and that its Last-Modified
predates our first attempt, so it's a single consistent snapshot. The final MD5 verifies it. Both files postdate the 2026-11-15
listing quoted earlier. The CID-Mass MD5 is identical across both listings.

## 2. Pipeline audit: what was corrected before any full run

The original script was written but never executed. Changes made:
- Malformed records were silently skipped. They're now counted per reason, with examples.
- Formula/mass wasn't carried to stage 2. There's now a **streaming merge-join on CID**, with unmatched rows counted on both sides.
- Ordering wasn't checked. The run now fails loudly on any non-ascending CID, on both inputs. The first version of `merge_join` missed
  disorder in the stream tail. The unit test caught it, and it was fixed with a per-iterator validator.
- Outputs weren't atomic. Each stage now writes to `.tmp` and renames on success. Stage 1 is reused only when its MD5, rules and limit match.
- Mass bounds: [156.5 × (1 − 20 ppm), 1159.5 × (1 + 20 ppm)]. The host's "157 to 1,159 Da" is rounded, and 20 ppm is the widest candidate window used.
  The bounds were widened slightly, never narrowed. Elements: C, H, N, O, P, S, F, Cl, Br, I. Carbon required. Uncharged formula. Stage 2: single component, no isotope labels.

## 3. Validation on real data (3,000,000-line sample)

- Both files: 4 and 2 tab fields respectively on every line. Strictly ascending CIDs. Identical CID sets. No empty SMILES.
- Independent re-parse (separate code, no project imports): **0 keep/reject mismatches and 0 value mismatches over 5,000 random CIDs**.
  Aggregate kept is identical (2,728,568). No duplicates.

## 4. Full run (`stage2_manifest.json`, `stage2_independent_check.json`)

| Metric | Result |
|---|---:|
| Records processed (each file) | 124,863,650 (independent newline count matches for both) |
| Malformed records | 0 (CID-Mass) / 0 (CID-SMILES) |
| Duplicate or out-of-order CIDs | 0 (checked inside the run and independently across part boundaries) |
| Stage-1 survivors (mass / elements / charge) | **113,308,139 (90.75%)**. Removed: out of range 4,755,210; charged 2,922,906; disallowed element 3,746,294; no carbon 131,101 |
| Stage-1 rows without SMILES | 0 |
| Stage-2 survivors (single component, no isotopes) | **105,536,722 (84.52% of all; 93.14% of stage 1)**. Removed: multi-component 7,406,618; isotope-labelled 364,799 |
| Parquet parts | 227 (stage 1) / 212 (stage 2), all fully readable, row counts equal to metadata |
| Output size | stage 1 947 MB, stage 2 2.0 GB (sample outputs 83 MB) |
| Elapsed time | 49.9 min (stage 1 20.9 min, stage 2 29.0 min) |
| Peak memory (working set) | 416 MB |

**Sample vs full (91% vs 84.5%).** The sample was the *oldest* 3M CIDs. Retention by CID range (`retention_by_cid_range.json`) is 90.6% for
CIDs below 3M, 83–96% for most ranges, and **65.0% for the newest CIDs (150M–180M, 24.6M rows)**. Those have more charged, out-of-range and
multi-component records. So the discrepancy is sampling bias, not a pipeline fault. First-N-line samples of PubChem aren't representative, which is
why the RDKit benchmark samples uniformly across all parts.

## 5. Stage-3 benchmark (`stage3_benchmark.json`; 20,000 structures, fixed seed, uniform over all 212 parts)

- Operations: MolFromSmiles → NP-likeness (Ertl, RDKit Contrib) → standard InChIKey14 → exact mass. RDKit 2026.03.3. 0 failures in the sample.
- **Throughput: 0.371 ms per structure wall-clock with 4 workers.** Effective parallelism is 3.24. A 1→4 worker speed-up of 2.18× was measured on a 2,000-structure subset,
  where process start-up dominates. CPU time per structure: median 1.14 ms, p99 2.4 ms, max 30 ms. Peak 486 MB.
- **Full-run estimate:** 105.5M × 0.371 ms = **10.9 h**. With a conservative ×1.3 for parquet I/O, the slow tail and thermal or contention effects: **14.1 h. That exceeds the 10 h gate.**
- Extra storage for stage 3 output (key, mass, score): about 1.5–2 GB. RAM stays under 1 GB when streamed per part.

## 6. NP-likeness threshold calibration

| Threshold | PubChem kept | Est. PubChem structures | COCONUT natural products kept | exp06b gap structures kept (87) |
|---:|---:|---:|---:|---:|
| −2.0 | 91.5% | 96.5 M | 99.7% | 100% |
| −1.0 | 52.1% | 55.0 M | 91.3% | 100% |
| −0.5 | 31.3% | 33.1 M | 80.9% | 100% |
| 0.0 | 15.5% | 16.3 M | 70.9% | 100% |
| 0.5 | 7.5% | 7.9 M | 58.8% | 100% |
| 1.0 | 3.8% | 4.0 M | 47.9% | 100% (by construction) |
| 1.5 | 2.0% | 2.1 M | 38.0% | 33.3% (29/87) |
| 2.0 | 1.0% | 1.0 M | 25.6% | 12.6% (11/87) |

- The 87 gap structures were *selected* with NP score ≥ 1.0, so they only inform thresholds above 1.0, where they show steep losses.
  They're calibration evidence only. rare_np_class2 wasn't used.
- **The NP-likeness score is a weak natural-product classifier.** Even a lenient threshold of 0.0 discards 29% of COCONUT's actual natural products. Thresholds
  above 1.0 lose most PubChem-only gap structures. The test also includes "synthetic molecules that might plausibly occur in nature", which a strict NP filter
  would remove.

## 7. Implications

- Even the strictest scientifically defensible threshold leaves millions of PubChem structures (4M at 1.0, 16M at 0.0), against 477k in COCONUT.
  Within a 10 ppm window that means pools 10–30× larger than COCONUT's. The analog-transfer ranker's MRR (0.40 on rare NPs with a pool of about 40) will
  drop as pools grow. Whether the extra coverage (rare-NP coverage from about 41% to about 67%, exp06b) outweighs that has to be measured with the ranking
  protocol on a PubChem-only query set. **No leaderboard gain is claimed.**
- The threshold should therefore be chosen by downstream MRR, not by coverage alone.

# exp01: precursor-mass and adduct constrained candidate baseline

**Status: done. The `random` and `mass` rankers are valid. The `popularity` ranker is INVALID (leak), and exp01b replaces it.**

- Design (pre-registered): `config.json`
- Code: `run.py`, `src/casmi/adducts.py`, `src/casmi/evaluation.py`
- Outputs: `results.json`, `per_molecule.csv`, `adduct_mass_check.csv`, `run.log`
- Data: reference index sha256 `9423f90e…`, splits_v1 (hashes are in results.json)
- Seed 20261116. Python 3.13.7, RDKit 2026.03.3, pyarrow 26.0.1.
- Runtime 896 s, of which about 80 s per official-scorer call. The peak memory wasn't recorded because the probe had a bug (fixed for exp01b: 626 MB).

## Results (window 10 ppm; official MRR@25 equals the key-based MRR, with 0 disagreements)

| Query set | Pool median (p90) | Recall@pool | random | mass |
|---|---:|---:|---:|---:|
| np_class1 | 13 (70) | **1.000** | 0.332 | 0.421 |
| p1_random | 79 (220) | 0.000 | 0 | 0 |
| p1_nplike | 92 (222) | 0.000 | 0 | 0 |
| p2_nplike | 84 (230) | 0.000 | 0 | 0 |

Coverage on np_class1 by window: 3 ppm 0.876, 5 ppm 0.976, 10 ppm 1.000, 20 ppm 1.000.

## Findings

1. **The adduct mass table is correct.** The neutral-mass error against the labelled structure is small for all 10 test adducts
   (`adduct_mass_check.csv`). The water-loss adducts are within about 2–4 ppm.
2. **There's a systematic +1 to +2 ppm offset in positive mode on timsTOF** (median [M+H]+ +2.18 ppm, n = 5,403). Negative mode is +0.2 to +0.7 ppm.
   A 3 ppm window loses 12% of answers. Use ≥ 10 ppm, or correct the offset per ion mode.
3. **The novel sets score 0 by construction.** This confirms the splits remove the answer from the train-only pool. Scoring on these sets
   needs an external structure database.
4. **Once mass is fixed, the remaining ambiguity is small but real.** There's a median of 13 isobaric candidates on np_class1.
   Mass alone gets 25% top-1. The pool is much denser in drug-like chemistry (median 79–92).

## Leak found after the run

The `popularity` ranker read `n_libs` from `molecules.parquet`, which counts *all* training spectra, including the held-out
enveda-np-examples rows. Its 0.922 is invalid. The fix is recorded as a new experiment, **exp01b**, and these numbers weren't overwritten.

**Decision:** keep the 10 ppm candidate generation as stage 1. Use mass as a tiebreak feature only.

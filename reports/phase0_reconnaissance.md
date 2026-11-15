# Phase 0 — Competition and project reconnaissance

Date: 2026-11-16. Status labels: **[OFFICIAL]** = stated on the Kaggle competition pages or in the
metric notebook; **[VERIFIED]** = checked directly in this repository; **[HYPOTHESIS]** = still to be tested;
**[UNVERIFIED]** = claimed earlier, but there's no artifact to back it up.

Sources:
- Overview / Evaluation: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview
- Data: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data
- Rules: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules
- Metric notebook (version 14): https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank

---

## 1. Project state [VERIFIED]

| Item | State |
|---|---|
| Git | `main` has **no commits**. Only `data/` is untracked. There is no `.gitignore`. |
| `src/ scripts/ notebooks/ experiments/ reports/ tests/ configs/` | **All empty.** |
| `data/interim`, `data/processed` | Empty. |
| `data/raw` | train.parquet (3,033,286,496 B), test.parquet, sample_submission.csv are present. |
| venv | Python 3.13, rdkit 2026.9.2, numpy 2.5.4, pyarrow 26.0.1, kaggle 2.2.5, tqdm, PyYAML. No pandas or polars. |
| Hardware | 12 logical cores, **~7.3 GB RAM**. |

**There is no code or output for any of the audits described in the brief** (dataset audit, structural
integrity, identity reconciliation, tautomer audit). Their numbers are **[UNVERIFIED]** and can't be
reproduced. These numbers are also consistent with the Parquet metadata: 2,539,608 rows, 21 row groups and 18 columns.

Schema [VERIFIED]: the train columns are `ingest_lib, normalized_smiles, inchikey, inchikey14,
molecular_formula, ionization_mode, instrument_type, adduct, adduct_orig, precursor_mz,
precursor_error_ppm, ms2_mzs, ms2_normalized_intensities, num_peaks, base_peak_intensity,
collision_energy_ev (list), collision_energy_orig, collision_energy_orig_units`. Test has 12 columns: no
formula and no structure.

## 2. Competition objective [OFFICIAL]

- **Metric:** MRR@25 at the molecule level. Each molecule scores 1/rank of the first correct guess, or 0 if none is correct.
- **Correctness:** the guess and the answer each go through `MolFromSmiles` → `RemoveStereochemistry` →
  `TautomerEnumerator().Canonicalize` (default params) → `MolToInchiKey()[:14]`, using **RDKit 2026.03.3**.
  This means stereo and tautomers are free. Protomer and charge variants that share an IK14 also count as correct.
  The answer key can hold several comma-separated acceptable SMILES.
- **Duplicates** aren't rejected, but each one wastes a rank. Unparseable guesses count as non-matches and still use a rank.
  **Fewer than 25** guesses is allowed. A row must have at least one guess. Rows with nulls, duplicate IDs, or
  more than 25 guesses cause the submission to be rejected.
- **Code competition:** notebook only, ≤ 9 h on CPU or GPU, **internet off**, output must be named `submission.csv`.
  Freely available public external data and pretrained models are allowed.
  5 submissions per day; choose 2 final submissions; winners are ranked on the private leaderboard. The public/private split fraction isn't published.
- **Hidden test set:** about 1,500 timsTOF spectra of about 400 molecules, 1–16 spectra per molecule (median 3), monoisotopic mass 157–1,159 Da.
  It uses 10 adducts, including `[M-H2O+H]+`, `[M-2H2O+H]+` and `[M-H2O-H]-`. These three don't appear in the local test file.
- **The local test.parquet is made of training examples.** It is replaced by the hidden set when the notebook is re-run.
  Its statistics (adduct mix, count of 1,213) **say nothing about the real test distribution**.
- **Novelty classes** (the mix is hidden): (1) has public spectra, so library retrieval can reach it; (2) is in PubChem or COCONUT
  but has no public spectra, so database retrieval is needed; (3) isn't in PubChem, so it needs de novo prediction.
- Test molecules are natural-product-like. `enveda-180` (1.15M spectra, same timsTOF) is **synthetic drug-like**.
  `enveda-np-examples` (250 molecules, 1,151 spectra) comes from the same instrument and pipeline as the test set.

## 3. Critical risks (ranked)

1. **The scoring identity differs from the earlier audit.** The metric strips stereo *before* tautomer canonicalization,
   using RDKit 2026.03.3. Any dedup, grouping or evaluation done with 2026.9.2, or without stereo stripping, will
   differ from the scorer on edge cases. *Mitigation:* pin rdkit==2026.3.3. A cp313 Windows wheel exists on PyPI.
2. **Candidate coverage limits the score.** Retrieval over the training set can't reach class 2 or class 3 molecules.
   If those classes are large, a train-only retrieval system has a hard ceiling. We need an offline structure DB
   (COCONUT, plus a filtered PubChem subset), packaged as a Kaggle Dataset.
3. **The formula isn't given at test time.** Precursor m/z plus the adduct (which may be in-source water loss) must
   constrain candidates. Mass windows, the adduct table and isotope handling are easy to get wrong.
4. **Validation that's too easy.** A random molecule split mostly measures how well we re-find compounds measured in other libraries
   (class-1 behaviour). It overstates performance on classes 2 and 3 and on the timsTOF natural-product domain.
5. **Domain shift.** Instrument heterogeneity, CE units (NCE converted to eV is approximate), and drug-like
   chemistry in enveda-180 that's out of the test chemical space.
6. **Runtime and memory.** We have 7.3 GB RAM locally. The 9 h offline Kaggle limit includes canonicalizing about 10k
   candidates and scoring spectra against them.
7. **No reproducibility base.** There are no commits, no `.gitignore`, and the audits don't exist as code.

## 4. Validation design (proposal)

- **Unit:** the molecule, keyed by **scoring IK14**, i.e. the official canonicalization recomputed with 2026.03.3. Never split by spectrum row.
- **P1 — molecule-disjoint:** group k-fold on scoring IK14. Every library's copy of a molecule stays on one side.
- **P2 — structural generalisation:** group by Murcko scaffold or by fingerprint clusters (Tanimoto ≥ ~0.7 linkage).
  This approximates classes 2 and 3, where the exact molecule isn't in the reference set.
- **Domain-matched query sets:** draw validation *queries* only from timsTOF spectra. Use `enveda-np-examples` as a held-out
  "closest to test" query set, plus NP-like molecules from enveda-180. Re-map adducts to the 10 test adducts.
- **Class-stratified reporting:** report separately (a) queries whose molecule still has spectra in the reference set via another library
  (class-1 analogue) and (b) queries with the molecule removed entirely (class 2/3 analogue). The leaderboard is a
  mix of these with unknown weights.

## 5. Strategy, ranked by expected value per cost

1. **Scoring-identity module plus local metric** that exactly replicates the official notebook. Cheap and essential.
2. **Molecule-level reference index:** scoring IK14, a representative SMILES, monoisotopic mass, formula, and per-library spectrum pointers.
3. **Baseline A:** precursor-mass and adduct constrained candidate list from the training structures, ranked by prior (frequency). Gives a floor and measures coverage.
4. **Baseline B:** spectral retrieval (cosine / modified cosine / spectral entropy, with peak curation) and aggregation over a molecule's spectra.
   This is likely the biggest single gain for class 1.
5. **External candidate DB** (COCONUT, then a mass-filtered PubChem NP-like subset) plus a structure-aware reranker:
   fingerprint prediction from spectra (MIST/DreaMS-style or a small model), and fragment–substructure compatibility. Required for class 2.
6. **Hybrid learned ranker** (gradient boosting on retrieval, mass and fingerprint features), trained on P1/P2 folds.
7. **De novo or analog generation** for class 3 (e.g. analog edits of top hits). This is expensive, so do it only after 1–6 are measured.

## 6. Immediate next milestone

**M1 — Reproduce the official scoring identity locally and freeze the project baseline.**
- Pin `rdkit==2026.3.3` in the venv.
- `src/casmi/identity.py`: a verbatim port of `canonicalize_smiles_to_ik14` and `heavy_atom_composition`.
- `src/casmi/metric.py`: a port of `score()`, without pandas (same validation errors), plus a `tests/test_metric.py` reproducing the notebook's doctests.
- `.gitignore` (data/, .venv/) and a first commit.
- Acceptance: all doctest cases pass under 2026.03.3, and the version check raises an error on mismatch.

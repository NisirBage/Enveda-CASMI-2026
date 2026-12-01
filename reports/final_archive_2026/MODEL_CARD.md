# Model card — sub006 (exp18 learned reranker, deployed in exp19)

## Intended task
Rank candidate structures for molecules measured by MS/MS (timsTOF format of the Enveda CASMI 2026 competition), producing ≤ 25 SMILES
per molecule for MRR@25 scoring.

## Inputs and outputs
- **Inputs:** competition `train.parquet` (reference spectra, used for spectral matching and neighbour search) and `test.parquet`
  (query spectra: m/z, intensities, precursor m/z, adduct, ionization mode); bundle `casmi26-bundle-v6` (`structure_map.parquet`,
  `coconut.parquet`, `frag_index.parquet`, `frag_masses.parquet`, `frag_manifest.json`, `rerank_model.json`, `sub006_settings.json`,
  `casmi` package).
- **Output:** `submission.csv` with `molecule_id` and up to 25 `;`-separated SMILES per row.

## Candidate-generation boundary
**The system ranks candidates from the existing pools only:** training structures and COCONUT 2026-11 entries within 10 ppm of the
estimated neutral mass (pipeline2, as in sub002). It does not add structures from PubChem, does not generate new structures, and does
**not** solve unrestricted de novo identification of genuinely novel molecules. A molecule absent from both pools cannot be found.

## Architecture
1. sub002 candidate stage and scores (`src/casmi/pipeline2.py`): training candidates scored by entropy similarity (s1); COCONUT candidates
   by analog transfer from the top-10 spectral neighbours (λ·s2, λ = 1.5).
2. Features per candidate (`src/casmi/rerank_features.py`), 11 in total: base score, is_coconut, |ppm|, f_sqrt, f_count, f_int,
   f_noshift, f_top5 (fragment-explanation variants from precomputed bond-cut fragments), log(1 + number of fragments), rank percentiles
   of base and f_sqrt within the query.
3. Score = w · standardized features (pairwise logistic regression, L2 = 100; weights in `experiments/exp18/model.json`, sha256
   `a388e9ab…`). Order by score, then |ppm|, then a fixed hash; top 25, padded with nearest-mass training structures.
   Largest standardized weights: |ppm| −1.45, log_nfrag −1.03, f_sqrt +1.01, base +0.86, f_count −0.72.

## Training data and validation
- 3,300 masked training queries from public-library spectra (class 2 at proximity P050/P070, class 1 with one library held out),
  labelled by fast InChIKey match; L2 chosen by 5-fold molecule-grouped CV with a class-1 guard (`experiments/exp18/config.json`, pre-registered).
- Fresh, family-disjoint evaluation against sub005: E3 P050 +0.037 ± 0.014 (primary), E3 P070 +0.023 ± 0.014, E4 (class 1) +0.004 ± 0.009.
  Reused timsTOF guards: np_class1 +0.032 ± 0.013, e180_class1 +0.004 ± 0.005. Public LB 0.285 (sub005 0.284; not distinguishable).

## Inference dependencies and deployment constraints
numpy and pyarrow only (no RDKit, no network). Verified offline: about 582 s and 2.2 GB peak working set locally (simulated Kaggle);
about 364 s on Kaggle. Requires `train.parquet` (3.0 GB) at inference and the 250 MB bundle. Candidate SMILES missing from the fragment
asset raise an error rather than scoring silently.

## Known failure modes
- Answer not in the candidate pool (class 3, or outside 10 ppm because of a wrong adduct/mass estimate): rank absent.
- Many same-composition isomers (median 34 per query at P050 in E2): ordering among isomers is the main residual error.
- Large, flexible candidates can explain peaks by chance; the model penalizes fragment count, which may also demote genuine large answers.
- Tautomer/protomer variants of the answer may appear as separate guesses (within-row duplicate keys: 9 in the local test file).

## Limitations
Validation on non-timsTOF fresh sets; one fresh primary set; leaderboard cannot resolve the difference from sub005; fragmentation is
an approximation (≤ 2 bond cuts, ±2 H shifts, protonated/deprotonated ions only). See `LIMITATIONS_AND_OPEN_QUESTIONS.md`.

## Appropriate and inappropriate claims
- Appropriate: "re-ranks sub002's training/COCONUT candidates; improved fresh low-proximity validation over sub005 by +0.037 ± 0.014; scored
  0.285 on the public leaderboard; reproduces exp18 exactly and runs offline without RDKit."
- Inappropriate: "better than sub005 on the leaderboard"; "identifies novel molecules"; "validated on timsTOF natural products" (only a
  reused guard is timsTOF NP); "generalizes to any instrument or library".

## Comparison with sub005
| | sub005 | sub006 |
|---|---|---|
| Score | sub002 score + 0.5 × f_sqrt (fixed rule) | learned weights on 11 features |
| Candidate pool | identical | identical |
| Evidence | fresh E2 P050 +0.060 over sub002; LB +0.047 over sub002 | fresh E3 P050 +0.037 over sub005; LB +0.001 over sub005 |
| Output sha256 | `b4b14ef8…` | `8cc705e2…` |

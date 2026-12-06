# CASMI 2026 molecular identification — final research archive

> **Addendum 2026-12-04:** exp20–exp23 and sub007 came after this archive. Final selection: sub006 + sub007. See `ADDENDUM_2026-12-04.md`.
>
> **Addendum 2026-12-06:** exp24–exp27 and sub009 (public LB 0.305). Final selection: **sub009 + sub006**. See `ADDENDUM_2026-12-06.md`.

Archive written 2026-11-26 at commit `09ebaf4` (branch `m1/scoring-identity`, working tree clean). The experimental phase is **frozen**.
This folder is documentation only: nothing in it changes any experiment, submission, model or registry.

## The task
The Enveda CASMI 2026 Kaggle competition asks, for each unknown molecule given as one or more MS/MS spectra (timsTOF; precursor m/z,
adduct, ionization mode), for up to 25 ranked candidate structures (SMILES). Scoring is MRR@25: a guess counts if its structure
matches the answer after the official canonicalization (stereochemistry removed, tautomer canonicalized, InChIKey first block; RDKit
2026.03.3, ported in `src/casmi/identity.py` and `src/casmi/metric.py`). The competition describes three novelty classes: (1) the molecule
has public spectra (library search can reach it), (2) it is in a structure database (PubChem or COCONUT) without public spectra,
(3) it is in neither. The class mix of the hidden test is not disclosed. The notebook runs offline on Kaggle (9 h limit).

## How the project evolved
| Submission | System | Public LB |
|---|---|---:|
| sub001 | class-1 spectral matching over training structures (entropy similarity, 10 ppm) | 0.144 |
| sub002 | + COCONUT 2026-11 candidates ranked by analog transfer from spectral neighbours | 0.237 |
| sub003 | + 12.3M PubChem candidates (exp10) | 0.225 |
| sub004 | + single-edit generated candidates (exp12) | 0.235 |
| **sub005** | sub002's candidates re-ranked with an in-silico fragmentation score (exp16b) — **backup** | **0.284** |
| **sub006** | sub002's candidates re-ranked by a learned pairwise model on 11 RDKit-free features (exp18) — **primary** | **0.285** |

Turning points:
- **exp10 / exp12** added candidates (PubChem, generated analogues). Both passed their pre-registered validation but did not move the
  leaderboard (sub003, sub004).
- **exp14 / exp15** diagnosed why: the validation stand-ins were "close-relative" sets; when the answer's close training relatives are held
  out (proximity strata P070, P050), the gains of both additions vanish, and only those low-proximity profiles reproduce the leaderboard.
- **exp16 → exp16b** introduced neighbour-independent fragmentation reranking with a corrected protocol (class-1-guarded selection,
  fresh family-disjoint evaluation). Deployed as **sub005**, it gave the first leaderboard gain since sub002 (+0.047).
- **exp18** learned a pairwise reranker; on fresh sets it improved over sub005 (E3 P050 +0.037 ± 0.014). Deployed as **sub006**, it tied
  sub005 on the public leaderboard (+0.001, within noise).

## Final selection
**Primary: sub006. Backup: sub005.** sub006 is primary because of its fresh validation evidence (exp18), **not** its leaderboard score:
the 0.285 vs 0.284 difference is within public-leaderboard noise (paired SD ≈ 0.015–0.020). See `FINAL_DECISION.md`.

## Navigating this archive
| Document | Contents |
|---|---|
| `FINAL_DECISION.md` | the decision record (one page) |
| `FINAL_TECHNICAL_REPORT.md` | the full research report, sub002 → sub006 |
| `MODEL_CARD.md` | what sub006 is, does and does not do |
| `EXPERIMENT_INDEX.md` | every experiment and submission, with paths |
| `REPRODUCIBILITY.md` | how to reproduce outputs, at three levels of effort |
| `LIMITATIONS_AND_OPEN_QUESTIONS.md` | limitations, classified by severity and scope |
| `ARTIFACT_MANIFEST.md` + `artifact_hashes.json` | file sizes and SHA-256 of every final artifact, freshly computed, compared with existing manifests |
| `ARCHIVE_AUDIT.md` | consistency audit of this archive |

Source material outside this folder: `experiments/REGISTRY.md`, `submissions/REGISTRY.md`, `experiments/exp*/README.md`,
`submissions/sub00*/PROVENANCE.md`, `reports/FINAL_MODEL_SELECTION.md`.

## What is reproducible
- **Final outputs from existing artifacts:** yes, locally and offline, from the competition data plus the bundles in `data/processed/`
  (git-ignored, present on this machine; hashes in `ARTIFACT_MANIFEST.md`). Expected `submission.csv` hashes are recorded.
- **Assets and evaluations:** yes, with RDKit 2026.03.3 and the recorded scripts, but some steps take hours (fragment asset ~54 min) and
  later experiments depend on cached scoring outputs of earlier ones.
- **Historical experiments from raw data:** possible in principle (all scripts and configs are committed), but the chain is long,
  machine-sensitive (one run needed 2 workers to fit memory) and requires the external data (Kaggle data, COCONUT 2026-11), which must be
  obtained separately with network access. See `REPRODUCIBILITY.md`.

## Most important limitations
1. Fresh evaluation sets use public-library (non-timsTOF) spectra; the test is timsTOF.
2. sub006 vs sub005 is unresolved on the leaderboard; private-leaderboard ordering is unknown.
3. Both systems only rank candidates already in the training or COCONUT pools within 10 ppm; molecules in no database (class 3) are not
   solved.

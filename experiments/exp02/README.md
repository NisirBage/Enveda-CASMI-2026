# exp02: spectral nearest-neighbour reranking of mass-window candidates

**Status: done. Decision: retain `ent_meanmax` as the class-1 ranker. Reject popularity fusion.**

- Design (pre-registered): `config.json`
- Code: `run.py`, `src/casmi/{candidates,spectra}.py`
- Outputs: `results.json`, `per_molecule.csv`, `run.log`
- splits_v2, seed 20261116, RDKit 2026.03.3. Runtime 292 s. Peak working set 1.69 GB (includes memory-mapped file pages).
- 294,306 spectra were streamed from train.parquet. 1.18 M spectrum pairs were scored.
- Changes made only after the smoke test, for memory reasons (no effect on results): dictionary-encoded metadata, buffered row-group reads, and freeing metadata before loading peaks.

## Results (official MRR@25 matches the key ranks, 0 disagreements)

| Ranker | np_class1 (250) | e180_class1 (500) |
|---|---:|---:|
| mass (exp01) | 0.421 | 0.146 |
| popularity (exp01b) | 0.867 | **0.236** |
| cos_meanmax | 0.912 | 0.894 |
| **ent_meanmax** | **0.914** (R@1 0.856, R@5 0.980) | **0.899** (R@1 0.842, R@5 0.974) |
| ent_max | 0.905 | 0.876 |
| ent_rrf_pop | 0.909 | 0.654 |

The median candidate pool is 13 on np_class1 and 74.5 on e180_class1. Recall@pool is 1.0 on both.

## Interpretation

1. **Spectral matching across instruments works.** When the answer has public reference spectra, timsTOF queries
   against Orbitrap and other library spectra put it at rank 1 in about 85% of cases. The score is stable across both class-1 analogues,
   while popularity collapses from 0.87 to 0.24. This confirms that exp01b's popularity result was a selection artefact.
2. **Entropy and cosine are statistically tied.** The paired difference is +0.002 ± 0.005 on np_class1 and +0.005 ± 0.003 on e180_class1.
   Entropy is kept because it's slightly better and needs no intensity-transform choice.
3. **Mean-of-max beats max** (−0.009 / −0.023). Agreement across a molecule's spectra matters more than one lucky match.
4. **Popularity fusion doesn't help.** It's neutral on np_class1 and hurts e180_class1 badly (−0.245). Rejected.
   Popularity may come back as one feature in a learned ranker, but only if validated on e180_class1.

## Error analysis (ent_meanmax)

- **Failures are mostly isomer confusion.** In failed cases the answer still scores well (median 0.52 / 0.66), but a different isobaric candidate
  scores higher (0.64 / 0.78). Only about 20–28% of failures have a weak answer match (< 0.3).
- **No same-mode reference spectrum:** 2 of 250 and 7 of 500 answers. These mostly fail. Cross-mode evidence or structure-based scoring is needed.
- **More query spectra help:** np_class1 scores 0.89 with 1 spectrum, 0.84 with 2–3, 0.94 with 4–7 and 0.99 with 8+.
  e180_class1 scores 0.61 with 1 spectrum (n = 6) and 0.87–0.92 with more.
- **Negative mode is weaker:** 0.875 on np_class1 and 0.782 on e180_class1 (n = 18 / 34).
- **Reference library:** e180_class1 matches come almost entirely from pluskal_ms2 (474/500), so that set measures timsTOF → MSnLib transfer.
  np_class1 is spread across gnps, pluskal, riken, massbank and mona. msdial is weakest (0.76, n = 7).
- **Pool size isn't the limiting factor:** pools of more than 150 candidates still score 0.86 on e180_class1.

## What this means for the competition

- For hidden **class-1** molecules, this system should land near **0.9 MRR**, provided their spectra are in the training corpus.
- **Classes 2 and 3 still score 0.** The answer isn't among the training structures, and for those molecules no reference spectra exist anywhere.
  The leaderboard score is therefore roughly 0.9 × (fraction of class-1 molecules). The next large gain must come from
  **candidate generation from structure databases (COCONUT, PubChem) plus structure-aware scoring** (spectrum → fingerprint or fragmentation),
  not from further tuning of the spectral match.

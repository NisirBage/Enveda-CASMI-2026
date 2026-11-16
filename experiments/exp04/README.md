# exp04: class-2 ranking of COCONUT candidates by analog transfer

**Status: done. Both analog transfer and the COCONUT prior beat random by a wide margin. Neither is validated as the
winner yet, because the prior's advantage is probably a selection artefact (see interpretation).**

- Design (pre-registered): `config.json`. Code: `run.py`, `src/casmi/fragindex.py` (tested against pairwise entropy).
- splits_v3 `np_class2` (250 natural products; all answer spectra removed). COCONUT 2026-11 candidates within 10 ppm,
  deduplicated by fast InChIKey14: median **40** distinct candidates per molecule. Recall@pool is 0.996.
- Neighbour index: 706,080 training reference spectra (≤ 2 per molecule and mode), 152 MB. The whole-library search for
  250 molecules took 54 s. Total runtime 464 s, peak 1.8 GB.

## Results (np_class2, MRR@25)

| Ranker | MRR@25 | R@1 | R@5 | R@25 | Official MRR@25 |
|---|---:|---:|---:|---:|---:|
| random | 0.142 | 0.040 | 0.236 | 0.636 | |
| mass | 0.185 | 0.072 | 0.272 | 0.688 | |
| **coconut_prior** (entries per structure) | **0.551** | 0.448 | 0.676 | 0.904 | 0.553 |
| analog_top1 | 0.413 | 0.288 | 0.564 | 0.784 | |
| **analog_max** | **0.509** | 0.364 | 0.676 | 0.900 | 0.512 |
| analog_wmean | 0.498 | 0.360 | 0.664 | 0.904 | |

The official scorer is slightly *higher* than the key-based rank for 2–3 molecules. Candidates are deduplicated by the fast key, so a tautomer of
the answer under a different fast key can sit higher in the list, and the official metric counts it as correct. The key-based numbers are therefore conservative.

## Interpretation

1. **Analog transfer works when close analogues exist.** Here's analog_wmean against the prior, split by how close the answer is to its nearest
   spectral neighbour:

   | Best-neighbour Tanimoto | n | analog_wmean | coconut_prior |
   |---|---:|---:|---:|
   | < 0.3 | 71 | 0.206 | 0.487 |
   | 0.3–0.5 | 36 | 0.422 | 0.529 |
   | 0.5–0.7 | 63 | **0.592** | 0.507 |
   | ≥ 0.7 | 80 | **0.718** | 0.652 |

   The two signals are complementary. Analog transfer wins when the spectral neighbours are close analogues. The prior wins when they aren't.
2. **The prior's lead is probably inflated, as popularity was in exp01b.** np_class2 molecules are the host's "deliberately common" natural
   products. Well-known compounds have many COCONUT records (different sources and stereo forms), which is exactly what this prior counts.
   On class 1 a similar prior fell from 0.87 to 0.24 on a less biased set (exp02). The paired difference against analog_wmean is
   −0.053 ± 0.035, which isn't significant.
3. Random is 0.14 here because the distinct pool is smaller than the 75 raw COCONUT rows reported in exp03.

## Decision

- **Retain** both signals. Don't fuse them, and don't weight them, using np_class2 alone: it would tune toward the common-compound bias.
- **Next:** build a less popularity-biased natural-product class-2 set to measure the prior honestly. Use rarer natural products (high NP-likeness,
  spectra in only one library, present in COCONUT), queried with their own non-timsTOF spectra and fully removed from the reference.
  Fusion (exp05) is then evaluated on both sets.

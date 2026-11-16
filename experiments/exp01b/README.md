# exp01b: exp01 with a leakage-free popularity prior

**Status: done.** Parent: exp01. The only change is that popularity counts come from the query set's reference spectra (`config.json`).
Run with `python experiments/exp01/run.py experiments/exp01b`. Runtime 200 s, peak memory 626 MB.

## Results (np_class1, official MRR@25, 0 key/official disagreements)

| Window | random | mass | popularity |
|---|---:|---:|---:|
| 5 ppm | 0.372 | 0.412 | 0.857 |
| 10 ppm | 0.332 | 0.421 | **0.867** (recall@1 0.792, @5 0.976, @25 1.000) |

## Interpretation: this number is mostly a property of the validation set, not of the method

- The np_class1 answers appear in a median of **7** reference libraries, and 95.6% appear in at least 3.
  Among all molecules with public non-timsTOF spectra, the median is **1** library and only 14% appear in at least 3.
  The host chose these compounds to be "deliberately common". So "pick the most widely measured isomer" is close to an oracle here.
- We don't know whether the hidden class-1 molecules (from complex extracts) are this common. **The 0.867 should be treated as an upper bound
  on what a popularity prior is worth, not as an expected leaderboard contribution.**
- The prior is legitimate at test time, because it's computed from public reference data. It's worth keeping as one ranking feature.
  But spectral evidence must carry the ranking whenever popularity is uninformative.

## Error analysis (popularity ranker; 52 of 250 not at rank 1)

- By mode: positive 0.889, mixed 0.860, negative 0.794 (n = 18).
- By spectra per molecule: 1 spectrum 0.774, then 2–3 0.808, 4–7 0.907, 8+ 0.935.
- Failures are cases where a more widely measured isomer shares the mass. Spectral matching has to break those ties.

## Decision

- **Retain** popularity as a candidate feature.
- **Do not** use np_class1 alone to set its weight.
- Before exp02, add a less popularity-biased class-1 query set: the 2,289 enveda-180 molecules that also have non-Enveda spectra.
  Then report spectral-only ranking alongside the hybrid.

# exp24 / sub008 leaderboard probe: protocol fixed before the build

Written 2026-12-04, after exp23's result (commit `984e871`) and the closure (`8696ac2`), and before any deployment build, upload or
leaderboard reading. Decided by the user: submit exp23's model as an **exploratory probe**, although neither exp22's nor exp23's
pre-registered rule was met.

## What is submitted
sub008 = exp23's frozen system, deployed RDKit-free and with nothing re-tuned:
- the fingerprint MLP `data/processed/exp23/fp_model.npz` (epoch 19, sha256 `a108eded…`);
- the 14-feature pairwise reranker `experiments/exp23/model.json` (L2 1000);
- over sub006's candidates (training + COCONUT, λ 1.5).

Before upload it must reproduce exp23's rankings exactly on E8 P050, E8 P070, E9, np_class1 and e180_class1, and pass an offline
simulation with format checks.

## What it measures
The public-score difference Δ = LB(sub008) − LB(sub006 = 0.285). From exp23's validation and the exp15 mixture shares (class 1 0.16,
COCONUT class 2 0.25), the expected Δ is about +0.002. The paired SD of one submission's public score is about 0.015–0.02. So the probe
**cannot confirm an effect of the expected size**. It can only detect a much larger transfer, for example from timsTOF spectra, or a
deployment fault.

## Pre-specified reading (applied as written, whatever the score)
| Observed Δ | Reading | Final selection (2 submissions) |
|---|---|---|
| Δ ≥ +0.030 | Fingerprint features help far more on the hidden test than in validation | **sub008 + sub007** (sub008 replaces sub006) |
| −0.030 < Δ < +0.030 | Not distinguishable from sub006 (the expected outcome) | **sub006 + sub007** (unchanged) |
| Δ ≤ −0.030 | Harmful on the public test, or a deployment fault: check the deployment | **sub006 + sub007** (unchanged) |

Rationale for the middle row: sub008 differs from sub006 only by three features with a small, non-significant validation gain. sub006
has the stronger evidence, so a tie keeps it.

## Limits
- One submission. No second probe or variant follows from this result without a new pre-registered experiment.
- The probe is not evidence that exp22's or exp23's rule should have been met; their "rule not met" verdicts stand.
- The public/private split and the class mix are unknown.

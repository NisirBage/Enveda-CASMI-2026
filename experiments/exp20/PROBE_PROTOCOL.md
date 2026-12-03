# sub007 leaderboard probe — protocol fixed before the build

Written 2026-12-02, after exp20's results and before any deployment build, upload or leaderboard reading. Decided by the user:
submit exp20's model as an **exploratory probe**, although exp20's pre-registered rule was not met (E6 P050 loss 0.01025 > 0.01).

## What is submitted
sub007 = exp20's frozen model (`experiments/exp20/model.json`, L2 1000, 12 features) over training + COCONUT + PubChem (NP ≥ 1)
candidates, deployed RDKit-free. Nothing is re-tuned. It must reproduce exp20's rankings exactly on the 7 evaluation sets before upload.

## What it measures
The public-score difference Δ = LB(sub007) − LB(sub006 = 0.285). Under the exp15 post-hoc mixture (class 1 0.16, COCONUT class 2 0.25,
PubChem-only share s, rest unreached), using exp20's fresh-set effects: Δ ≈ −0.003 + 0.249·s, so ŝ = (Δ + 0.003) / 0.249.
With a single-submission paired SD of ≈ 0.015–0.02, ŝ has an SE of ≈ 0.06–0.08: the probe can only detect a share of about 10% or more.
The estimate also assumes hidden PubChem-only molecules behave like E5 (public-library, NP ≥ 1, P050); that is untested for timsTOF.

## Pre-specified reading (applied as written, whatever the score)
| Observed Δ | Reading | Final selection (2 submissions) |
|---|---|---|
| Δ ≥ +0.030 | PubChem-only share is substantial (ŝ ≳ 0.13) | **sub007 + sub006** |
| −0.030 < Δ < +0.030 | not distinguishable from sub006 | **sub006 + sub007** (sub007 replaces sub005) |
| Δ ≤ −0.030 | sub007 is harmful on the public test | **sub006 + sub005** (unchanged) |

Rationale for the middle row: sub005 and sub006 behave almost identically (public 0.284 / 0.285), so keeping both adds little. sub007
differs from sub006 only by PubChem candidates, with a bounded measured cost (≤ 0.01 on every non-PubChem fresh set and guard). If the
final score is the better of the two selected submissions (the usual Kaggle rule — to be confirmed on the competition's rules page before
selecting), pairing sub006 with sub007 hedges the unknown PubChem-only share at little cost.

## Limits
- One submission; no second probe or variant follows from this result without a new pre-registered experiment.
- The probe is not evidence that exp20's rule should have been met; the README's "rule not met" stands.
- The public/private split is unknown; the private share of PubChem-only molecules could differ.

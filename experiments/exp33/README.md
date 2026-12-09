# exp33: PubChem documentation prior on sub010 (designed, not run)

Pre-registration: `config.json` (sha256 `4064c0a411002fa0bc4357ce4a0b26ccef8c027d38c4ec27c597308c1b8ef4d6`), written 2026-12-08 before the data were downloaded or anything was computed.

## Idea
- **Source:** the public 0.465–0.527 notebooks re-order candidates by `z(ranker) + 0.15 · pop`.
- **The prior:** `pop = ln(1 + PubChem substance records) + ln(1 + PubMed articles)`. It favours well-documented structures among
  same-mass candidates.
- **Our pipeline has no such prior.** exp33 applies it with the fixed public weight to sub010's order. Nothing is tuned.

## Data
`pool_popularity.csv` (181 MB) and two readme files from the public Kaggle dataset
`dmitriigluzdov/casmi26-pubchem-popularity-prior` (PubChem public-domain information). The 69 GB fingerprints and the 106 M PubChem tier
are not used. The download needs the user's approval.

## Decision rule
sub010_pop vs sub010:
1. E10_P050 gain > 3 SE (fourth use of E10).
2. E11_P050 gain > 0, checked with exp32's E11-blocked models.
3. Loss ≤ 0.01 on E10_P070, E9, np_class1 and e180_class1.

**If met:** sub011 is deployed, and the final pair becomes **sub011 + sub010** (one system without the prior). **If not:** it stays
sub010 + sub009.

## Stated in advance
Validation answers all have training spectra, so they tend to be better documented than hidden molecules. The validation gain should
overstate the leaderboard gain, which is expected to be about +0.02 (range 0 to +0.05).

**Cutoffs:** evaluation by 11 Dec, sub011 verified by 13 Dec.

## Result (2026-12-08): rule met
Run: `run.py --stage pop` (`pop_summary.json`; pop = log1p substances + log1p PubMed, max deviation 0.001 from the CSV's pop) and
`--stage eval` once (`eval.log`, `results.json`, `per_molecule.csv`).
- The first eval attempt stopped at model loading, before any rank: the 16-feature loader is `casmi.cerank.load_model_ce`, not
  `fprank`. Logs are kept as `eval_attempt1_loader_error.*`.
- **Baselines** reproduce exp29 (sub010) and exp32 (sub010b) exactly on every set.
- **Match rates:** 91–97% of candidates have a pop value.
- **Top-1 changes:** about 30% of queries on E10/E11, and 3% on e180_class1.

Paired SEs are clustered by molecule.

| Set | n | sub010 | + 0.15·pop | Gain ± SE (z) |
|---|---|---|---|---|
| **E10_P050** | 2000 | 0.5469 | 0.6178 | **+0.0709 ± 0.0056 (12.6)** |
| E10_P070 | 2000 | 0.5503 | 0.6171 | +0.0669 ± 0.0054 |
| E10_np05 | 690 | 0.5117 | 0.5873 | +0.0756 ± 0.0098 |
| **E11_P050** (b-models) | 304 | 0.5676 | 0.6450 | **+0.0773 ± 0.0135 (5.7)** |
| E11_P070 (b) | 304 | 0.5734 | 0.6468 | +0.0735 ± 0.0135 |
| E11_np05 (b) | 125 | 0.5000 | 0.5716 | +0.0716 ± 0.0220 |
| E9 | 300 | 0.8517 | 0.8467 | −0.0050 ± 0.0113 |
| np_class1 | 250 | 0.8581 | 0.9279 | +0.0698 ± 0.0149 |
| e180_class1 | 500 | 0.9173 | 0.9095 | −0.0078 ± 0.0034 |

**Decision (pre-registered): rule met.**
- (1) E10_P050 z 12.6 > 3.
- (2) E11_P050 gain > 0.
- (3) The largest guard loss is e180_class1 at −0.0078, within 0.01.

sub011 is to be deployed. The final pair becomes **sub011 + sub010**.

**Reported only:**
- **Other fixed weights:** gains on E10_P050 / E11_P050 / e180_class1 are
  - w 0.05: +0.046 / +0.040 / −0.001
  - w 0.10: +0.065 / +0.068 / −0.004
  - w 0.25: +0.065 / +0.075 / −0.021
  - w 0.50: +0.019 / +0.037 / −0.174
  - The pre-registered 0.15 sits on a broad optimum. Large weights hurt class 1 badly.
- **Learned variant** (pop weight 0.86): +0.088 / +0.098, but −0.030 on E9 and −0.013 on e180_class1.

**Reading:**
- The prior is the largest effect in this project.
- As stated in advance, validation answers are better documented than hidden molecules, so the leaderboard gain should be smaller.
- Only molecules whose answer is among our candidates can gain.

## Deployment, leaderboard and final pair (2026-12-08)
- **sub011** was deployed (exp34: identical to exp33 on 5,050 queries; Kaggle output byte-identical) and scored **0.277** on the public
  leaderboard (sub010 0.287, sub009 0.305).
  - Δ vs sub010 is −0.010, within one public SD.
  - The expected Δ was +0.02 to +0.04, so the result is about 1.5–3 SD below expectation.
- **Reading:** this is the third validated gain in a row (sub009 → sub010 → sub011) that did not appear on the public set. It suggests
  our validation sets differ from the hidden molecules: every validation answer has training spectra and tends to be well documented.
  The public notebooks apply the same prior mainly in a PubChem channel, which we do not have.
- **Deviation from the pre-registration:** exp33 named the final pair sub011 + sub010, chosen without the leaderboard. On 2026-12-08
  **the user chose sub011 + sub009** after seeing the public scores.
  - It keeps one selected system without the documentation prior (sub009), as the pre-registration intended.
  - It replaces sub010 with sub009, which is similar on validation and best on the public set.
  - This choice is leaderboard-informed and recorded as a deviation.

# Submission registry

Never overwrite a submission directory. Record the leaderboard score here once Kaggle returns it.

| Name | System | Git commit | np_class1 | e180_class1 | Public LB | Notes |
|---|---|---|---:|---:|---:|---|
| sub001_exp02 | exp02 ent_meanmax via `casmi.pipeline` (train-only candidates, 10 ppm, entropy mean-of-max, padded to 25) | d0c01b8 (+ pipeline commit) | 0.914 | 0.899 | **0.144** | First submission, made on 2026-11-16 from the notebook page. Kaggle notebook `nisirsanangbage/casmi26-exp02-retrieval` v2 ran in 110 s and produced a byte-identical submission.csv; the CLI submit was refused ("no access"), so it must be submitted from the notebook page. Calibrates the share of class-1 molecules: expected LB ≈ 0.9 × class-1 fraction |

Local checks for sub001: the official format rules pass; all 10,000 guesses parse under RDKit 2026.03.3; there are no duplicate scoring keys per row.
The notebook dry run on simulated `/kaggle/input` gave a byte-identical file (sha256 9e094567…), in 114 s locally.
| sub002_exp05 | exp05: class-1 entropy matching + COCONUT analog transfer, λ = 1.5 (`casmi.pipeline2`) | (this commit) | 0.830 | 0.891 (e180) | **0.237** | rare_np_class2 0.399, np_class2 0.448. Kaggle notebook `nisirsanangbage/casmi26-exp05-coconut` v1 ran in 522 s with output byte-identical to the local file (sha256 6731a5e8…) |
| sub003_exp10 | exp10: sub002 + PubChem analog transfer, NP ≥ 0, weight λ·μ = 1.5 × 0.8 (`casmi.pipeline2` + `pubchem.parquet`, 12.3M structures) | (this commit; see PROVENANCE.md) | 0.809 | 0.888 (e180) | **0.225** | Submitted by the user from the notebook page (2026-11-19). Kaggle notebook `nisirsanangbage/casmi26-exp10-pubchem` v1 ran in 737 s with output byte-identical to the local file. Validation: pc_gap 0.134 (sub002 0.014), rare_np_class2 0.380 (0.399), objective 0.383 (0.343). Offline simulation byte-identical (sha256 447907bf…), 345 s, 3.65 GB |
| sub004_exp12 | exp12 via precomputed single-edit asset (`casmi.generated`, 3.64M products of 277,566 training structures), λ = 1.5, μ_g = 1.0 | (this commit; see PROVENANCE.md) | 0.813 | 0.881 (e180) | **0.235** | Submitted by the user from the notebook page (2026-11-19); public LB 0.235. Kaggle notebook `nisirsanangbage/casmi26-exp12-generated` v1 ran in ~1,006 s with output byte-identical to the local file. Validation: np_class3 0.113 (sub002 0), np_class2 0.431 (0.448), rare_np_class2 0.356 (0.399). Identical to exp12 at every stage (exp13). Offline simulation byte-identical (9411ad12…), 279 s, 2.89 GB |
| sub005_exp16b | exp16b: sub002 candidates re-ranked by sub002 score + 0.5 x fragment-explanation score (`casmi.fragrank`, 753,506 structures precomputed) | (this commit; see PROVENANCE.md) | 0.823 | 0.904 (e180) | **0.284** | Submitted by the user from the notebook page (2026-11-24). Kaggle notebook `nisirsanangbage/casmi26-exp16b-fragments` v1 ran in ~435 s with output byte-identical to the local file. Fresh validation: E2 P050 0.305 (sub002 0.245), E1 0.828 (0.826). Identical to exp16b at every stage (exp17). Offline simulation byte-identical (b4b14ef8...), 418 s, 2.97 GB |
| sub006_exp18 | exp18: sub002 candidates re-ranked by a pairwise logistic model on 11 RDKit-free features (`casmi.learnrank`) | (this commit; see PROVENANCE.md) | 0.855 | 0.907 (e180) | **0.285** | Submitted by the user from the notebook page (2026-11-24). Kaggle notebook `nisirsanangbage/casmi26-exp18-learnrank` v1 ran in ~364 s with output byte-identical to the local file. Fresh validation vs sub005: E3 P050 0.347 (0.310), E4 0.909 (0.904). Identical to exp18 at every stage (exp19). Offline simulation byte-identical (8cc705e2...), 582 s, 2.2 GB |
| sub007_exp20_probe | exp20 (rule NOT met; exploratory probe): sub002 candidates + PubChem NP ≥ 1, re-ranked by a pairwise logistic model on 12 RDKit-free features (`casmi.pcrank`) | (this commit; see PROVENANCE.md) | 0.854 | 0.907 (e180) | **0.284** | Submitted by the user from the notebook page (2026-12-03); public LB 0.284 (Δ vs sub006 −0.001: middle row of the probe protocol). Kaggle notebook `nisirsanangbage/casmi26-exp20-pubchem-probe` v1 ran in ~1,188 s with output byte-identical to the local file. Reading fixed in advance by experiments/exp20/PROBE_PROTOCOL.md. Fresh validation vs sub006: E5 P050 +0.249, E6 P050 −0.010, E7 −0.003. Identical to exp20 at every stage (exp21). Offline simulation byte-identical (65fd7107...), 481 s, 1.86 GB |
| sub008_exp23_probe | exp23 (rules NOT met in exp22/exp23; exploratory probe): sub002 candidates re-ranked by a pairwise logistic model on 11 fragment + 3 fingerprint-model features (`casmi.fprank`) | (see PROVENANCE.md) | 0.859 | 0.908 (e180) | pending | Kaggle notebook `nisirsanangbage/casmi26-exp23-fingerprint-probe` v1 ran in 424 s with output byte-identical to the local file (2fa6dce8...). Reading fixed in advance by experiments/exp24/PROBE_PROTOCOL.md (expected Δ vs sub006 ≈ +0.002). Validation vs sub006: E8 P050 +0.005, E8 P070 +0.010, E9 −0.001. Identical to exp23 at every stage (exp24) |
| sub009_exp26_v3fp | exp26 arm A (pre-registered rule met): sub002 candidates re-ranked by a pairwise logistic model on 11 fragment + 3 fingerprint-model features from exp25's GPU-trained V3_deep MLP | (see PROVENANCE.md) | 0.846 | 0.924 (e180) | **0.305** | Submitted by the user from the notebook page (2026-12-06); public LB 0.305 (Δ vs sub006 +0.020; expected about +0.006, public paired SD 0.015–0.02, so z about 1). Kaggle notebook `nisirsanangbage/casmi26-exp26-v3-fingerprint` v1 ran in 461 s with output byte-identical to the local file (51c7fc1d...). Validation vs sub006: E10 P050 +0.022 ± 0.003 (z 7.2), E10 P070 +0.021, E9 −0.006, np_class1 −0.009. Identical to exp26 at every stage (exp27); offline simulation 400 s, byte-identical (51c7fc1d...). Proposed final pair sub009 + sub006 |
| sub010_exp29_contrastive | exp29 (pre-registered rule met): sub002 candidates re-ranked by a pairwise logistic model on 11 fragment + 3 fingerprint-model (V3_deep) + 2 contrastive-embedding features (`casmi.cerank`) | (see PROVENANCE.md) | 0.858 | 0.917 (e180) | **0.287** | Submitted by the user from the notebook page (2026-12-06); public LB 0.287 (Δ vs sub009 −0.018; expected about +0.008, public paired SD 0.015–0.02, so z about −1). Kaggle notebook `nisirsanangbage/casmi26-exp29-contrastive` v1 ran in 496 s with output byte-identical to the local file (5a45dd1f...). Validation vs sub009: E10 P050 +0.031 ± 0.005 (z 5.9, second use of E10, 3 SE bar), E10 P070 +0.025, E9 +0.010, np_class1 +0.012, e180 −0.007. Identical to exp29 at every stage (exp30); offline simulation 621 s, byte-identical (5a45dd1f...). Proposed final pair sub010 + sub009 |
| sub011_exp33_popularity | exp33 (pre-registered rule met): sub010 ranking, then z(score) + 0.15 · PubChem documentation prior (`casmi.poprank`; public dataset casmi26-pubchem-popularity-prior) | (see PROVENANCE.md) | 0.928 | 0.910 (e180) | **0.277** | Submitted by the user from the notebook page (2026-12-08); public LB 0.277 (Δ vs sub010 −0.010; expected +0.02 to +0.04). Kaggle notebook `nisirsanangbage/casmi26-exp33-popularity` v1 ran in 550 s with output byte-identical to the local file (5690757d...). Validation vs sub010: E10 P050 +0.071 ± 0.006 (z 12.6, fourth use of E10, 3 SE bar), E11 P050 +0.077 ± 0.014 (E11-blocked models), np_class1 +0.070, E9 −0.005, e180 −0.008. Identical to exp33 at every stage (exp34); offline simulation 269 s, byte-identical (5690757d...). Pre-registered final pair sub011 + sub010; **user chose sub011 + sub009** after the public scores (deviation recorded in exp33) |
| sub012_exp35_pubchem_prior | exp35 (pre-registered rule met): training + COCONUT + PubChem NP ≥ 1 candidates, 17-feature pairwise logistic model (V3c/C1c), then z(score) + 0.15 · PubChem documentation prior (`casmi.pcpoprank`) | (see PROVENANCE.md) | 0.922 | 0.910 (e180) | **0.286** | Submitted by the user from the notebook page (2026-12-09); public LB 0.286 (Δ vs sub011 +0.009; expected +0.00 to +0.05). Kaggle notebook `nisirsanangbage/casmi26-exp35-pubchem-prior` v1 output byte-identical to the local file (403acc2d...). Validation vs sub011c: E5 P050 (PubChem-only) +0.268 ± 0.022 (z 12.3), E6 P050 +0.000, E11 P050 −0.000, E7 +0.006, np_class1 −0.001. Identical to exp35 at every stage (exp36); offline simulation 493 s, byte-identical (403acc2d...). **Final pair (user, 2026-12-09): sub012 + sub009** |

## Reading sub001 (public LB 0.144)

The class-1 MRR in validation is about 0.90, and classes 2 and 3 score 0 by construction. That puts the share of class-1 molecules on the public set at about 0.144 / 0.90 ≈ **16%**.
If the hidden class-1 molecules are harder than our validation sets (say MRR 0.6), the share is about 24%. Either way, **at least ~75% of public-LB molecules
are class 2 or 3**, and no train-only system can score them. The public split covers only part of ~400 molecules, so the standard error is around ±0.03.

## Reading sub002 (public LB 0.237, +0.093 over sub001)

A simple mixture model, LB ≈ c1·MRR1 + c2c·MRR2, uses MRR1 ≈ 0.85 (sub002 class-1 validation) and c1 ≈ 0.16 (from sub001).
That leaves 0.237 − 0.136 ≈ 0.10 from COCONUT-reachable class-2 molecules. With MRR2 ≈ 0.40 (rare_np_class2 validation) that's a share
c2c ≈ 25%. If the real class-2 ranking is weaker (MRR2 ≈ 0.3), the share is about 34%. So roughly **40–60% of public-LB molecules still score 0**:
they're PubChem-only class 2 or class 3. Standard error is around ±0.03 per submission, so these shares are rough.

## Reading sub003 (public LB 0.225, −0.012 vs sub002)

sub003 = sub002 + PubChem candidates (exp10: NP ≥ 0, μ = 0.8). The pre-registered validation objective rose by +0.040, but the public LB fell
by 0.012. With the same mixture model and the measured validation deltas:
- class 1 (c1 ≈ 0.16, ΔMRR −0.003 to −0.021) → −0.000 to −0.003;
- COCONUT-reachable class 2 (c2c ≈ 0.25–0.34, ΔMRR −0.019) → about −0.005 to −0.006;
- so PubChem-only class 2 contributed about −0.012 + 0.008 ≈ **−0.004 (≈ 0 within noise)**.
At the in-pool MRR seen on pc_gap (≈ 0.34), even a 10% PubChem-only share would have added ≈ +0.03, so the public set holds **few PubChem-only
class-2 molecules our ranker can place, or the ranker works much worse on them than on pc_gap** (pc_gap is 63% GNPS synthetic analogues and may
not resemble Enveda's test molecules). The −0.012 itself is within the ±0.03 single-submission noise (the paired noise between two submissions is
smaller, but per-molecule data aren't available), so the result is "no detectable gain", not a proven loss.
Implication: the zero-scoring 40–60% of the public set is mostly class 3 or otherwise out of reach of database retrieval. Keep sub002 as the
primary final selection unless the private split is expected to differ.

## Reading sub004 (public LB 0.235, −0.002 vs sub002)

sub004 = sub002 + exp12 single-edit candidates (μ_g = 1.0). Validation predicted about +0.03 to +0.06 *if* np_class3 represents the
hidden class 3. Mixture reading with the measured validation costs:
- class 1 (share 0.16–0.24, ΔMRR −0.017) → about −0.003 to −0.004;
- COCONUT class 2 (share 0.24–0.33, ΔMRR −0.017 on np_class2 to −0.043 on rare_np_class2) → about −0.004 to −0.014;
- so the generated candidates recovered roughly **+0.005 to +0.016** on the unreached 43–60%, i.e. an MRR of about 0.01–0.04 there,
  against 0.113 on np_class3. Hidden class-3 molecules are reached far less often than the simulated class 3 suggests.
The −0.002 is well inside single-submission noise (±0.03), so the result is "no detectable change"; the split above is a model, not a measurement.
Second time a validation gain on a constructed set failed to transfer (after sub003). sub002 (0.237) and sub004 (0.235) are statistically tied.

## Reading sub005 (public LB 0.284, +0.047 vs sub002)

sub005 = sub002 + exp16b's fragment reranking (LIN_0.5), submitted as a single pre-specified confirmation test.
- **Direction confirmed.** +0.047 over sub002 (0.237) is about 2.1-3.4 paired SD above zero, using the paired-noise SDs estimated for
  sub003/sub004 (0.014-0.022 for a public split of 100-200 molecules; sub005's own paired SD was not estimated). It is the first change
  since sub002 that moved the leaderboard, and the first whose validation evidence came from proximity-stratified, fresh sets.
- **Larger than predicted.** The pre-submission estimate was +0.01 to +0.015; the observed gain is about 1.5-2.5 SD above that range.
  Plausible (not established): the exp14 mixture under-counted COCONUT-reachable molecules. Its "unreached" remainder scored 0 for every
  earlier system, but at low proximity sub002 ranks 28% of COCONUT-reachable answers below 25 (exp15, A P050) - such molecules look
  unreached on the leaderboard yet can be lifted into the top 25 by better ranking. The public split is small, so the size of the gain
  is uncertain even though its sign is not.
- **Selection.** sub005 is the best public score (0.284 vs 0.237 for sub002). Validation found no class-1 cost (E1 +0.002,
  np_class1 -0.007, e180 +0.013), so sub005 is the primary final selection; sub002 is the conservative second.
- Lever confirmed: ranking among database candidates without close relatives. Further work there should keep the exp16b protocol
  (guarded selection, fresh family-disjoint evaluation) and use the leaderboard only for single pre-specified confirmations.

## Reading sub006 (public LB 0.285, +0.001 vs sub005)

sub006 = sub002 candidates re-ranked by exp18's learned model, submitted as a single pre-specified confirmation test.
- **No detectable difference from sub005** (0.284): +0.001 is far inside single-submission paired noise (SD roughly 0.015-0.02).
- The pre-submission expectation was about +0.02 to +0.03; the observation is about 1-1.5 SD below that range, so the result neither
  confirms nor rules out exp18's smaller validation step (E3 P050 +0.037 +- 0.014). The public split cannot resolve effects this size.
- **Final selection:** sub006 and sub005 are statistically tied on the leaderboard. sub006 has the stronger validation (fresh E3 +0.037
  over sub005, timsTOF np_class1 +0.032, no class-1 loss), so it is the primary; sub005 (simpler, one fewer learned component) is the second.

## Reading sub007 (public LB 0.284, −0.001 vs sub006) — exp20 leaderboard probe

sub007 = sub006's candidates plus PubChem NP ≥ 1 candidates, re-ranked by exp20's 12-feature model. exp20's pre-registered rule was
**not met**; sub007 was submitted as a single exploratory probe. Its reading was fixed beforehand in `experiments/exp20/PROBE_PROTOCOL.md`
and is applied here as written.
- **Δ = 0.284 − 0.285 = −0.001**, inside (−0.030, +0.030): **not distinguishable from sub006**.
- Implied hidden PubChem-only share: ŝ = (Δ + 0.003) / 0.249 ≈ 0.01, with an SE of about 0.06–0.08. This is consistent with no share
  at all, and it rules out (at roughly 2 SE) a share of 15% or more if E5's effect transferred. It cannot separate "no PubChem-only
  molecules" from "PubChem-only molecules whose spectra rank differently from E5's".
- **Final selection (per protocol): sub006 + sub007.** sub007 replaces sub005 as the second selection. sub005 and sub006 are near
  duplicates on the leaderboard. sub007 differs from sub006 only by the PubChem candidates, with a measured cost of at most 0.01 on every
  non-PubChem fresh set. Confirm on the competition's rules page that the final score is the better of the two selected submissions.
- Per the protocol, no further probe or variant follows from this result without a new pre-registered experiment.

## Closure (2026-12-04)

exp22 and exp23 (fingerprint-model features) did not meet their pre-registered rules, so no sub008 was built. Development is
closed. **Final selection: sub006 (primary) + sub007 (second)**; see `reports/final_archive_2026/ADDENDUM_2026-12-04.md`.

## Final selection update (2026-12-06)

exp26's pre-registered rule was met (arm A, E10 P050 +0.0220 ± 0.0031). sub009 was built, verified (exp27) and scored 0.305 on the
public leaderboard (sub006 0.285). **Final selection: sub009 (primary) + sub006 (second)**, as pre-registered in
`experiments/exp26/config.json`. This supersedes the 2026-12-04 closure; see `reports/final_archive_2026/ADDENDUM_2026-12-06.md`.
sub008 (exp24 probe) has not been submitted; it does not affect this selection unless its protocol's top row (Δ ≥ +0.030) occurs, in
which case the user decides.
Development closed on 2026-12-06 after exp28's feasibility check (`experiments/exp28/README.md`).

## Reading sub010 (public LB 0.287, −0.018 vs sub009)

sub010 adds exp29's contrastive-embedding features to sub009. On E10 (second use, 3 SE bar) it gained +0.031 ± 0.005 over sub009 with
no guard loss above 0.01. On the public leaderboard it scored 0.287, 0.018 below sub009 and 0.002 above sub006. The expected public Δ
was about +0.008. The public paired SD between neighbouring systems is about 0.015–0.02, so the drop is about 1 SD below zero and about
1.3 SD below the expectation. This is not evidence against the validation result. The opposite also holds: sub009's +0.020 over sub006
was about 1 SD above expectation, so part of that gap was probably noise too.

Pre-registered selection (`experiments/exp29/config.json`, "The leaderboard is not used"): **final pair sub010 + sub009**. The pair
includes both the validated best system and the best public score, so the choice does not hinge on which reading is right. See
`reports/final_archive_2026/ADDENDUM_2026-12-06.md`.

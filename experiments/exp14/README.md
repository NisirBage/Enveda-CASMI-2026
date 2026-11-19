# exp14: transfer-gap diagnostic — why sub003 and sub004 did not move the public leaderboard

**Status: done. Analysis only (no submissions, no weights tuned, sub002–sub004 untouched).** Pre-registered `config.json`
(sha256 `4a1b3e32…`, written 17:26, before the run) and `run.py` (`cf4df2b6…`) ran unchanged. `supplement.py` is **post hoc**:
it was requested after the pre-registration, adds descriptive analyses, and changes nothing in `run.py`'s results.
Outputs: `results.json` (`7743ecf4…`), `per_molecule.csv` (2,639 molecule × set rows; reciprocal rank of each system),
`supplement.json`, `supplement_per_molecule.csv`, logs. Runtime 2,080 s + supplement; peak 2.9 GB.

Public leaderboard scores used (from `submissions/REGISTRY.md`): sub001 0.144, sub002 0.237, sub003 0.225, sub004 0.235.

## Integrity
- All sets rebuilt exactly as in exp12/exp13 (np_class1 250, e180_class1 500, np_class2 250, rare_np_class2 500, pc_gap 476, C2p 187,
  C3 226, np_class3 250); no query excluded. Consistency checks reproduce earlier experiments exactly: sub002 np_class1 0.830050 (exp05),
  sub004 np_class3 0.113111 (exp12), sub003 rare_np_class2 0.379795 (exp10).
- sub001 is approximated by sub002's ranking with COCONUT removed (training candidates only); it reproduces sub001's validation
  np_class1 MRR (0.914). sub003 / sub004 use their deployed assets (PubChem NP ≥ 0, μ = 0.8; generated asset, μ_g = 1.0).

Validation MRR@25 by system (`results.json`):

| Set | sub001 | sub002 | sub003 | sub004 |
|---|---:|---:|---:|---:|
| np_class1 | 0.914 | 0.830 | 0.809 | 0.813 |
| e180_class1 | 0.899 | 0.891 | 0.888 | 0.881 |
| np_class2 | 0 | 0.448 | 0.434 | 0.431 |
| rare_np_class2 | 0 | 0.399 | 0.380 | 0.356 |
| C2p (PubChem-only analogue) | 0 | 0 | 0.303 | 0.080 |
| np_class3 (answer removed from COCONUT) | 0 | 0 | 0.142 | 0.113 |
| C3 (GNPS-heavy class-3 analogue) | 0 | 0 | 0 | 0.145 |

## H4 — leaderboard noise (pre-registered)
Paired SD of an LB difference vs sub002, from per-molecule reciprocal-rank differences, shares 0.20 / 0.28 / 0.52, public split of
n molecules (unknown): sub003 0.020 / 0.016 / 0.014 and sub004 0.022 / 0.018 / 0.015 for n = 100 / 150 / 200.
- Observed: sub003 −0.012 (z −0.6 to −0.9), sub004 −0.002 (z ≈ −0.1). **sub002, sub003 and sub004 are statistically indistinguishable;
  none can be called better.**
- But the face-value *predictions* are far from what was observed: sub004 predicted +0.039 to +0.061 (np_class3 proxy) or +0.053 to +0.080
  (C3), i.e. about 2–4 SD above the observation; sub003 predicted +0.05 to +0.08 (np_class3) or +0.12 to +0.18 (C2p), 3–10 SD above.
  "No transfer" is therefore not explained by noise alone, under these noise assumptions (paired SD from validation variances; public n unknown).

## H3 — mixture model (pre-registered) and identifiability
LB(s) = Σ_k c_k · MRR_k(s), shares c ≥ 0, Σ ≤ 1 (the rest scores 0 for every system), grid step 0.01, fitted on the 3 LB differences
(paired SD, n = 150) plus sub002's absolute score (SD 0.03). All 16 combinations of stand-in sets fit (χ² 0.4–5.3 on 4 points):

| Share (feasible range over all 16 combinations; every |z| ≤ 2) | Range |
|---|---|
| class 1 | 0.05–0.25 (best fits ≈ 0.16) |
| COCONUT class 2 | 0.17–0.37 (best ≈ 0.22–0.27) |
| PubChem-only class 2 *at the stand-ins' MRR* | **0.00–0.12** (best 0.00–0.03) |
| class 3 *at the stand-ins' MRR* | 0.00–0.37 with C3 as the stand-in, **0.00–0.12** with np_class3 (best 0.00–0.09) |

- Identifiable (roughly): the class-1 and COCONUT class-2 shares, mostly from sub001 → sub002.
- **Not identifiable:** the class-3 share (sub004's gain is small, so a small share at proxy MRR fits as well as a large share at low MRR);
  the "unreached" remainder (it scores 0 for every system and is unconstrained); the PubChem-only/class-3 split.
- Transfer factors (fraction of a stand-in's validation gain that would reproduce the LB, at shares 0.16–0.24 / 0.24–0.33 / 0.43–0.60):
  **sub004 6–16%** (np_class3: 0.07–0.16; C3: 0.06–0.13); **sub003 ≈ 0** (computed values −0.06 to −0.02, i.e. no gain at all).
- Leave-one-submission-out (post hoc; 4 shares, 3 fitted points, so under-determined): near-optimal fits predict the held-out score in wide
  ranges — sub002 0.13–0.25 (observed 0.237), sub003 0.21–0.35 (0.225, at or just inside the lower edge), sub004 0.21–0.31 (0.235),
  sub001 0–0.26 (0.144). Every observation is inside its range, so the model is not contradicted, but it predicts little.

## H1 — query-spectrum domain (pre-registered descriptors + post-hoc detail)
Cliff's δ against np_class1 (timsTOF, test domain; δ > 0 = closer neighbours):

| Set | timsTOF | Query peaks (median) | Entropy (median) | Top-1 spectral score, quartiles 25/50/75 | δ top-1 | δ top-10 | Neighbour family concentration (median pairwise Tanimoto) | δ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| np_class1 / np_class2 / np_class3 | 100% | 141 | 2.50 | 0.53 / 0.66 / 0.78 (np_class2: 0.47 / 0.61 / 0.72) | 0 / −0.15 | 0 / −0.05 | 0.20 | 0 / −0.05 |
| e180_class1 | 100% | 204 | 1.81 | 0.70 / 0.78 / 0.86 | +0.41 | +0.41 | 0.25 | +0.22 |
| rare_np_class2 | 0% | 14 | 1.54 | 0.41 / 0.59 / 0.80 | −0.13 | −0.14 | 0.18 | −0.12 |
| pc_gap | 0% | 38 | 2.13 | 0.54 / 0.70 / 0.88 | +0.14 | +0.19 | 0.29 | +0.28 |
| C3 | 0% | 62 | 2.66 | 0.56 / 0.71 / 0.87 | +0.18 | +0.24 | 0.36 | +0.41 |
| local test (format reference only) | 100% | 230 | 1.88 | 0.89 / 0.93 / 0.98 | +0.84 | +0.58 | 0.24 | +0.18 |

- **Partly supported.** The GNPS-heavy non-timsTOF sets (pc_gap, C3) have somewhat closer neighbours (small effects, δ 0.14–0.24) and
  clearly more concentrated neighbour families (δ 0.28–0.41). But rare_np_class2, also non-timsTOF, has *less* close neighbours (δ −0.13)
  and much sparser spectra (14 peaks). So "non-timsTOF ⇒ closer neighbours" is not general; library composition (GNPS combinatorial
  analogue libraries), not the instrument, is the better-supported driver, and instrument and library are confounded in these data.
- np_class3 uses the same timsTOF queries as np_class1, so H1 cannot explain sub004's gap with np_class3 as the proxy.
- The local test file's high scores reflect that its enveda-180 molecules are in the reference (class 1); it is a format reference only.
- sub002's np_class1 / np_class2 MRR barely changes across top-1 tertiles (0.82 / 0.81 / 0.86; 0.46 / 0.46 / 0.42): spectral closeness
  of the neighbours does not by itself predict ranking success there.

## H2 — structural-family density (pre-registered summary + post-hoc per molecule)
Nearest training structure (masked reference, answer excluded):

| Set | Nearest Tanimoto, quartiles 25/50/75 | Share with a relative ≥ 0.7 | Relatives ≥ 0.7 (median) | Share with none ≥ 0.5 | δ nearest vs np_class1 |
|---|---|---:|---:|---:|---:|
| np_class1 | 0.70 / 0.78 / 0.85 | 75% | 2 | 4% | 0 |
| np_class2 = np_class3 | 0.69 / 0.78 / 0.85 | 73% | 2 | 4% | −0.03 |
| e180_class1 | 0.58 / 0.65 / 0.72 | 30% | 0 | 4% | −0.54 |
| rare_np_class2 | 0.67 / 0.77 / 0.87 | 69% | 1.5 | 10% | −0.02 |
| C3 | 0.78 / 0.85 / 0.91 | 88% | 8.5 | 1% | +0.34 |

MRR by nearest-relative bin (n in brackets):

| Set | < 0.5 | 0.5–0.7 | ≥ 0.7 |
|---|---|---|---|
| np_class3, sub003 / sub004 | 0.045 / 0.000 (11) | 0.061 / 0.014 (57) | **0.173 / 0.151** (182) |
| C3, sub004 | 0.000 (2) | 0.077 (26) | 0.156 (198) |
| np_class2, sub002 | 0.212 (11) | 0.318 (57) | 0.503 (182) |

- **Established:** generation (and PubChem retrieval) gains come almost entirely from answers with a training relative at Tanimoto ≥ 0.7
  (np_class3: 0.151 vs 0.014 and 0). np_class3 is *not* unusually close relative to np_class1 (same molecules' chemistry; δ −0.03), but
  np_class1 itself is family-dense: 75% have a ≥ 0.7 relative, because Enveda's NP examples are well-studied known compounds. C3 is
  denser still (88%, 8.5 relatives).
- **Plausible explanation (not established):** the hidden unreached molecules have far fewer close training relatives than these
  known compounds. Since nearly all of the gain sits in the ≥ 0.7 bin, a 6–16% transfer factor is what one would see if only about
  5–12% of the hidden unreached molecules had such a relative (vs 73% in np_class3). This is consistent with H3 but not measured.

## Conclusions
**Established**
1. sub002, sub003 and sub004 cannot be distinguished on the public LB (|z| ≤ 0.9). No submission can be called better.
2. The validation-predicted gains of sub003 and sub004 are 2–10 paired SD above what was observed: the constructed proxies overstate
   transfer, beyond what noise explains (under the stated noise assumptions).
3. The PubChem and generation gains are concentrated in answers with a training relative ≥ 0.7; every constructed class-2/3 stand-in
   has 69–88% such answers.
4. Two of three non-timsTOF sets (GNPS-heavy) have more concentrated neighbour families; one (rare_np_class2) does not. Instrument and
   library are confounded.

**Plausible, not established**
- Hidden novel molecules have much lower family density than known compounds (the leading explanation for both failures).
- The public test holds few PubChem-only molecules that our ranker can place (sub003 transfer ≈ 0).

**Unresolved**
- True class shares (only class 1 ≈ 0.16 and COCONUT class 2 ≈ 0.22–0.27 are roughly identified), the public split size, and whether
  hidden class-1 MRR equals np_class1's.

## Data limitations
- timsTOF spectra in the training data are almost all **enveda-180** (1,153,785 spectra; 183,191 timsTOF molecules overall, mostly
  drug-like); only 1,184 come from the 250 natural-product examples. A timsTOF natural-product validation set is therefore limited to
  those 250 molecules.
- The local test file is enveda-180 training data (matched by precursor m/z, adduct and instrument — acquisition metadata, not proof
  of the hidden test's chemistry).
- Four LB points, one public split of unknown size; shares are model outputs, not measurements.

## Proposed validation design (not built; needs approval and its own pre-registration)
**Family-held-out timsTOF sets, stratified by structural proximity**, so that the proportion of answers with close training relatives
becomes an explicit, reported variable instead of a hidden one.
1. Families: Morgan r2 2048 on all 274,195 training structures; link two structures if Tanimoto ≥ 0.7 (and, separately, ≥ 0.5);
   a family is a connected component (single linkage). Families are assigned to folds by sha1(seed:family).
2. Queries: timsTOF spectra with a test adduct (mass 157–1159 Da). Two populations: (a) all 250 NP examples (test-domain chemistry,
   small), (b) enveda-180 molecules sampled to match np_class1's NP-score deciles where possible (large, drug-like).
3. Proximity strata, fixed before any scoring: S0 = whole family held out at 0.5 (nearest training relative < 0.5); S1 = family held
   out at 0.7 but not at 0.5 (0.5–0.7); S2 = only the molecule held out (≥ 0.7 relatives remain). Results are reported per stratum, and
   a mixture is computed for any assumed proximity profile instead of a single "class 3" number.
4. Exclusion (no leakage): for a held-out family, remove every spectrum and structure of every member from the reference (so they can
   never be spectral neighbours or generation parents) and, for the class-3 variant, from the COCONUT, PubChem and generated candidate
   pools, matched by official key (all same-composition candidates in each window canonicalized). Verify that the class-3 baseline MRR
   is exactly 0 and that no held-out key appears among neighbours or parents.
5. Independence: these molecules and families are disjoint from all previous query sets; one set per population, no reuse for selection.
6. Use: future decisions use the S0/S1 strata as the primary class-3 evidence. The four LB points serve only as a post-hoc consistency
   check of predictions written down beforehand, never to choose the design or its weights.

## Recommendation for the next experiment
Build the family-held-out timsTOF sets above (pre-registered), and re-evaluate sub002 / sub003 / sub004 on S0–S2 before any new method.
If, as H2 suggests, all three are equal on S0, effort should move to class-1 / COCONUT class-2 ranking (≈ 40% of the public set and
the only identified lever) or to genuinely de novo methods. Keep sub002 as the primary final selection; sub004 is statistically tied.

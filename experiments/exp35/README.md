# exp35: PubChem channel with the documentation prior (designed, running)

Pre-registration: `config.json` (sha256 `c621e48e17033292fcf4cf4546c7b56ae22688e902e121791748515c1c40acc2`), written 2026-12-08 before any model, feature or score was computed.

- **Candidates:** exp20's PubChem NP ≥ 1 candidates (2.32 M structures) are added to the pool.
- **Ranking:** a 17-feature reranker (sub010's 16 + is_pubchem), then `z(score) + 0.15 · pop`. PubChem candidates' pop comes from the
  public dataset's 106 M-row arrays.
- **Leakage fix:** exp22's fingerprint block did not cover the PubChem-only sets E5, TRPa and TRPb. V3 and C1 are therefore retrained
  on Rachel with those families blocked (V3c, C1c), and the deployed system would use the c-models themselves.
- **Rule** (vs sub011c, i.e. sub011 with the c-models):
  1. E5_P050 gain > 3 SE.
  2. Loss ≤ 0.01 on E6_P050, E6_P070 and E11_P050.
  3. Loss ≤ 0.01 on E7, np_class1 and e180_class1.

  **If met:** sub012. **If not:** the final pair stays sub011 + sub009.
- **Expected public effect:** +0.00 to +0.05.
- **Cutoffs:** evaluation by 11 Dec 12:00, sub012 verified on Kaggle by 13 Dec.

## Run (2026-12-08)
- **S1** (`s1_build.py`, `hpc/rachel.ps1 exp35`, log `hpc/rachel_exp35.out`):
  - The block grew from 32,725 to 35,446 keys, leaving 1,708,510 training spectra. Leak checks were 0 for E5/TRPa/TRPb and for E11.
  - **V3c:** Rachel job 31827, about 3.3 min/epoch on a busy node, selected epoch 29, sha256 `02a786b0…`.
  - **C1c:** job 31843, selected epoch 1, numpy-vs-torch difference 1.2e-7, sha256 `13ab6e40…`.
- **pcpop** (`pcpop_summary.json`):
  - The 106 M PubChem rows were streamed in chunks (the first attempt ran out of memory before writing anything).
  - 99.99% of the 2,319,979 NP ≥ 1 rows matched.
  - Median pop is 1.10 for PubChem candidates, against 2.08 for the pool.
- **E11 in exp20's form** (`e11.log`): 208 PubChem candidates per query, and 29,581 new structures fragmented. The first attempt failed on
  worker pickling before any feature was built (`e11_attempt1_pickle_error.*`).
- **Features** (`features.log`): 21 sets. PubChem candidates are 63–82% of each list.
- **Eval:** the first attempt failed on worker pickling after logging only weights and match rates, before any rank was computed
  (`eval_attempt1_pickle_error.*`). The evaluation was then run once (`eval.log`, `results.json`, `per_molecule.csv`).

## Result: rule met
exp35 vs sub011c (sub011 with the c-models); paired SEs clustered by molecule.

| Set | n | sub011c | exp35 | Gain ± SE (z) |
|---|---|---|---|---|
| **E5_P050** (PubChem-only) | 300 | 0.0072 | 0.2755 | **+0.268 ± 0.022 (12.3)** |
| E5_P070 | 300 | 0.0089 | 0.2847 | +0.276 ± 0.022 |
| E6_P050 (COCONUT) | 300 | 0.4254 | 0.4255 | +0.000 ± 0.009 |
| E6_P070 | 300 | 0.4365 | 0.4414 | +0.005 ± 0.008 |
| E11_P050 (COCONUT, c-blocked) | 304 | 0.6440 | 0.6438 | −0.000 ± 0.008 |
| E7 | 300 | 0.8897 | 0.8952 | +0.006 ± 0.006 |
| np_class1 | 250 | 0.9228 | 0.9220 | −0.001 ± 0.006 |
| e180_class1 | 500 | 0.9098 | 0.9095 | −0.000 ± 0.003 |

**Decision (pre-registered): rule met.**
- (1) E5_P050 z 12.3 > 3.
- (2) No loss on the COCONUT sets.
- (3) No class-1 loss above 0.001.

sub012 is to be deployed.

**Reported only:**
- The top-1 guess is a PubChem structure in 23% of E5 queries, but only in 0.0–1.0% of the other sets.
- Weight on is_pubchem: −1.83.
- **Without the prior** (raw 17-feature score): E5 +0.265, but E6 −0.119, E11 −0.090 and np_class1 −0.053. The prior is what removes
  exp20's cost on library molecules.

**Reading:**
- The prior lets PubChem candidates win only where nothing in the library fits, at no measurable cost elsewhere.
- As for every earlier gain, validation answers have training spectra. The public gain depends on how many hidden molecules are
  PubChem-only, and sub007 suggested few.

## Deployment, leaderboard and final pair (2026-12-09)
- **sub012** was deployed (exp36: identical to exp35 on 2,554 queries; Kaggle output byte-identical) and scored **0.286** on the public
  leaderboard.
  - Comparisons: sub011 0.277 (Δ +0.009, within one public SD), sub010 0.287, sub009 0.305.
  - This is at the low end of the expected +0.00 to +0.05, consistent with few PubChem-only molecules in the public set.
- **Final pair (user, 2026-12-09): sub012 + sub009.**
  - It replaces the earlier choice of sub011 + sub009: sub012 is sub011 plus the PubChem channel, with no validation cost and a higher
    public score.
  - sub009 remains the system without the documentation prior and the best public score.
  - exp35 left the pair to the user. The choice between sub011 and sub012 used the public leaderboard and is recorded as such.

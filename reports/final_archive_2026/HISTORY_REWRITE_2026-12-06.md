# Commit history rewrite, 2026-12-06

At the user's request, the `Co-Authored-By: Claude ...` trailer was removed from all 53 commit messages on `m1/scoring-identity` (`git filter-branch --msg-filter`). Files (trees), authors and dates are unchanged; every commit hash changed. Manifests and provenance notes written before the rewrite record the old hashes (e.g. `git_commit` in `submissions/*/manifest.json`); look them up here. The pre-rewrite history is kept locally only, as `refs/backup/pre-rewrite`.

| Old | New | Subject |
|---|---|---|
| `1390fe7` | `ecacb85` | M1: reproduce official CASMI scoring identity and MRR@25 locally |
| `dded306` | `b502151` | M2: molecule-level reference index keyed by scoring IK14 |
| `0fe97bf` | `6fb70ec` | M3: versioned validation splits and query sets (splits_v1) |
| `e9cd010` | `5da315e` | exp01/exp01b: mass+adduct constrained candidate baselines |
| `4fbcfdb` | `c953793` | splits_v2: add e180_class1 query set (less popularity-biased class-1 analogue) |
| `d0c01b8` | `dd7f223` | exp02: spectral entropy reranking of mass-window candidates |
| `8daf50b` | `1b406e1` | sub001: offline submission pipeline for the exp02 system |
| `b78b445` | `17de7e8` | kaggle notebook: fall back to extracting casmi.zip if the dataset isn't auto-extracted |
| `fea294b` | `4e74663` | kaggle bundle: add kernelspec (papermill requires it); record sub001 Kaggle run |
| `0ee3dc3` | `5414b37` | sub001: public LB 0.144 (~16% class-1 share implied) |
| `516a444` | `17e1482` | Restore submissions/REGISTRY.md (emptied by a failed write in 0ee3dc3) and record sub001 LB 0.144 |
| `fa151bd` | `58f57d7` | M6/exp03: COCONUT candidate source and np_class2 coverage study |
| `b7417f3` | `c72077d` | exp04: class-2 ranking of COCONUT candidates (analog transfer vs prior) |
| `cfc5ef0` | `aca518a` | splits_v4 + exp04b: rare natural-product class-2 set; prior was an artefact |
| `714a388` | `1c7fb51` | exp05 + sub002: class-1 matching merged with COCONUT analog transfer |
| `c1e2bb1` | `bed2fa9` | sub002: Kaggle notebook v1 ran in 522 s, output byte-identical to local |
| `9830ab0` | `b05f676` | sub002: public LB 0.237 (+0.093); implied ~25-34% COCONUT-reachable class 2 |
| `30ad8b9` | `62b669f` | exp06: PubChemLite covers only 3.9% of COCONUT's class-2 gap (rejected) |
| `389eb7b` | `2c0c83d` | exp06b: 44% of COCONUT's gap structures are in PubChem (sample of 200) |
| `fe19e3c` | `7b431c8` | exp07: full PubChem stages 1-2 (105.5M structures) and RDKit stage-3 benchmark |
| `2208abb` | `4fa41a6` | exp08: COCONUT-calibrated formula prefilter for PubChem (keeps 88.2%) |
| `2d6485c` | `7bfff2a` | PubChem stage 3 script: checkpointed RDKit scoring per part |
| `6bf2307` | `de049f7` | exp09: full PubChem stage 3 done (93.1M scored, 24.8M distinct keys at NP >= -0.5) |
| `b9ed207` | `d4c3d00` | exp10: PubChem candidates on sub002; pre-registered rule met (tau=0, mu=0.8), independently audited |
| `278ad9d` | `a8fc831` | sub003: PubChem NP>=0 asset, deployment path and audit (local only, not uploaded) |
| `1bcf9f0` | `3c09f88` | sub003: uploaded private bundle + notebook; Kaggle run byte-identical (737 s); not submitted |
| `81d891f` | `4f6746e` | sub003 public LB 0.225 (sub002 0.237): exp10's validation gain did not transfer |
| `75e4456` | `73a02ab` | exp11: class-3 diagnostic (43-60% of LB unreached; 44% of class-3 analogues within a small edit, 32% in test domain) |
| `4a00af4` | `5960c1f` | exp12: neighbour single-edit generation meets the pre-registered rule (np_class3 0 -> 0.113; objective +0.048 +- 0.009) |
| `dea4240` | `0c589d6` | sub004/exp13: exp12 single-edit candidates from an offline asset; identical to exp12 at every stage (local only) |
| `0eb9aa2` | `7bfdc9a` | sub004: uploaded private bundle + notebook; Kaggle run byte-identical (~1,006 s); not submitted |
| `c41a891` | `8de3804` | sub004: submitted by the user; public LB pending |
| `20569ae` | `b8ba1f2` | sub004 public LB 0.235 (sub002 0.237): exp12's np_class3 gain did not transfer detectably |
| `e4f0070` | `1dfa178` | exp14: transfer-gap diagnostic (analysis only) |
| `6aa0296` | `cdd0179` | exp15: proximity-stratified timsTOF validation run and recovery report |
| `0815997` | `c35cd98` | exp15 review: generation and PubChem gains vanish when close relatives are held out; only low-proximity profiles match the LB |
| `a0b3157` | `1ab2a54` | exp16: fragmentation reranking; pre-registered rule not met (selected rank blend breaks class 1) |
| `dcba7bd` | `d90913e` | exp16b: guarded selection picks LIN_0.5; fresh E2 P050 +0.060 +- 0.015, class-1 guards within limits (rule met) |
| `cfb5ea8` | `db6beec` | sub005/exp17: exp16b fragment reranking from a precomputed asset; identical to exp16b on 9 sets (local only) |
| `2cfc429` | `040ffba` | sub005: uploaded private bundle + notebook; Kaggle run byte-identical (~435 s); not submitted |
| `bf7a793` | `787f0e7` | sub005 public LB 0.284 (sub002 0.237): fragment reranking confirmed in direction |
| `fe9ffb9` | `b811056` | exp18: learned pairwise reranker beats sub005 on fresh E3 P050 (+0.037 +- 0.014), no class-1 loss (rule met) |
| `9c937a3` | `f30e635` | sub006/exp19: exp18 learned reranker deployed RDKit-free; identical to exp18 on 5 sets (local only) |
| `c63b915` | `557d941` | sub006: uploaded private bundle + notebook; Kaggle run byte-identical (~364 s); not submitted |
| `cdeb0d8` | `fba3bce` | sub006 public LB 0.285 (sub005 0.284): tied within noise; sub006 primary, sub005 second |
| `09ebaf4` | `030f35c` | Final model selection and closure audit: sub006 primary, sub005 backup (no inconsistencies found) |
| `83ec01d` | `3553e4f` | Final research archive and handover (reports/final_archive_2026) |
| `bcc33a5` | `777330a` | exp20 (PubChem + 12-feature reranker; rule not met), exp21 deployment, sub007 leaderboard probe |
| `aa450f7` | `dc2d6c2` | sub007 public LB 0.284 (sub006 0.285, delta -0.001): probe protocol middle row; final selection sub006 + sub007 |
| `f0c0415` | `b0b2a5d` | exp22 fingerprint model (numpy MLP) + FP reranker features: rule not met (E8 P050 +0.0073 +- 0.0037, z 1.98); no submission |
| `984e871` | `36ab310` | exp23 longer-trained FP model (epochs 9-20, second look at E8, 2.5 SE bar): rule not met (E8 P050 +0.0051 +- 0.0040, z 1.29) |
| `8696ac2` | `f39200e` | Closure: archive addendum for exp20-exp23; final selection sub006 + sub007 |
| `f9fa4ca` | `f0f4ed9` | exp24-exp27: sub008 probe, Rachel GPU fingerprint models, exp26 rule met, sub009 deployed |

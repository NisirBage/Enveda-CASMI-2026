# exp13: sub004 deployment — exp12's single-edit candidates from an offline-precomputed asset

**Implementation and equivalence experiment, not a new scientific experiment.** Reference: exp12 at commit `4a00af4`
(config sha256 `0707764c…`, results `7db5a83a…`, `src/casmi/generate.py` `3c961562…`, `src/casmi/pipeline2.py` `0a4b823b…`).
No rule, tolerance, scoring formula, neighbour selection or weight was changed; μ_g = 1.0 and λ = 1.5 are read from exp12 / exp05.
**Status: equivalent to exp12 at every stage on all six exp12 sets; RDKit-free inference verified offline. Local only — nothing uploaded,
submitted or pushed.**

## Reference behaviour (from the code at 4a00af4)
- Rules: the 26 reaction SMARTS in `casmi.generate.RULES`, each run once at every site (≤ 200 products per rule); parent stereo removed;
  products sanitized, single component, deduplicated by standard InChIKey14, parent key excluded. RDKit 2026.03.3.
- Seeds: the SMILES of each query's top-10 neighbours (`pipeline2` `nb_struct`, the representative structure of each neighbour key).
- Mass: `ExactMolWt` (monoisotopic, Da, float64); keep if |mass − m| / m · 1e6 ≤ 10, with m the estimated neutral mass.
- Walk: neighbours in rank order, each neighbour's products in generation order; keep the first occurrence of each key; drop keys that are
  already training or COCONUT candidates.
- Score: per candidate s2 = dot(w, Tanimoto) / Σw; final λ·μ_g·s2; `pipeline2.merge` ordering (score, |ppm|, hash).
  μ_g = 0 means no generated candidates at all (sub002).

## Asset (`scripts/build_generated_asset.py` → `data/processed/generated_v1/`, git-ignored)
- Parents: all **277,566** `structure_map` SMILES (every possible neighbour; built from train.parquet only), in file order. No validation
  answers, reference keys or test structures are read. Validation answers are training structures and therefore parents too; the query
  masks keep their spectra from ever seeding generation, which the equivalence below confirms.
- Products are stored once per SMILES, with provenance rows (parent, generation order, rule):
  **3,683,907 provenance rows, 3,639,422 products**; 276,442 parents with products, 1,124 without, 0 parse failures, 0 zero fingerprints.
  29,100 keys occur under more than one SMILES, so product identity is the SMILES (this preserves exp12's first-seen choice per query).
  Storing duplicate parent-product rows instead would add only 44,485 product rows (1.2%); the product table dominates size either way.
- Files: gen_products 208.4 MB, gen_provenance 31.7 MB, gen_parents 7.0 MB, gen_rules 3.4 kB (**247 MB**). Build 1,975 s (6 workers,
  batches of 5,000 parents). A smoke rebuild (3,000 parents) was byte-identical (determinism). Hashes: `gen_manifest.json`; log: `build_generated_v1.log`.
- Audit (`asset_audit.py` → `asset_audit.json`): hashes match; parents = structure_map in order; provenance offsets, order, ids and
  coverage consistent; **3,000 random parents re-generated with exp12's code: 40,098 products, 0 mismatches** (rule, SMILES, mass, key, order);
  0 products equal to their own parent. Audit-only collisions: 34,430 products equal another training structure and 713 equal a validation
  answer. Both are legitimate under exp12: a product already present as a candidate is dropped at query time, and answers never seed generation.

## Inference (`src/casmi/generated.py`; numpy + pyarrow only)
`GeneratedAsset` → `generated_candidates` (exp12's walk; parents looked up by SMILES; an absent parent raises KeyError, with no global
mass-window fallback) → `score_generated` (exp12's per-candidate arithmetic) → `pipeline2.merge(..., ext_mu = μ_g, ext_tau = −inf)`.
Entry points: `scripts/make_submission4.py`, `kaggle/casmi_submission_v4.py`; bundle: `scripts/build_sub004_bundle.py` and
`scripts/build_kaggle_bundle.py --system v4`. Tests: `tests/test_generated_asset.py` (statuses, offsets, retrieval = `edit_products`,
candidate walk, missing parent).

## Equivalence with exp12 (`equivalence.py --official` → `equivalence.json`, `equivalence.log`)
Both sides use the same scored caches, so neighbours are identical by construction (cache hashes recorded in `equivalence.json`).

| Set | Queries | Parents (all in asset) | Products compared (parents identical) | Mass-filter mismatches | Candidate lists / scores identical | Top-25 identical μ_g=1 / μ_g=0 | Ranks = exp12 committed | Answer generated (exp12) | Official MRR, deploy = exp12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| np_class1 | 250 | 2,500 | 62,679 (2,500) | 0 | 250 / 250 | 250 / 250 | 250 | 1 (1) | 0.812779 |
| e180_class1 | 500 | 5,000 | 53,193 (5,000) | 0 | 500 / 500 | 500 / 500 | 500 | 0 (0) | 0.880617 |
| np_class2 | 250 | 2,500 | 61,529 (2,500) | 0 | 250 / 250 | 250 / 250 | 250 | 1 (1) | 0.430576 |
| rare_np_class2 | 500 | 5,000 | 112,406 (5,000) | 0 | 500 / 500 | 500 / 500 | 500 | 1 (1) | 0.355588 |
| C3 (check) | 226 | 2,260 | 42,319 (2,260) | 0 | 226 / 226 | 226 / 226 | 226 | 38 (38) | 0.145428 |
| **np_class3** | 250 | 2,500 | 61,529 (2,500) | 0 | 250 / 250 | 250 / 250 | 250 | **44 (44)** | **0.113111** |

Objective 0.3482841527447889 in both (bit-identical). μ_g = 0 reproduces sub002's MRR on every set (0.830050, 0.890682, 0.448070, 0.398762).

**One discrepancy, resolved:** the first run (`equivalence_run1_sum_aggregation.*`) reported False because it averaged reciprocal ranks with
Python `sum()/len`, while exp12 used `numpy.mean`; three set MRRs differed by at most 2.2e-16 while every per-query rank was identical.
Aggregating exp12's own committed ranks both ways reproduced `results.json` only with `numpy.mean`. The checker now uses exp12's aggregator,
and every stage is identical.

## Local submission and offline simulation (measured)
| | Local (`make_submission4.py`) | Simulated Kaggle (`simulate_kaggle_run.py`, v4 notebook) |
|---|---|---|
| Molecules / guesses | 400 / 10,000 (5,139 training, 4,658 COCONUT, **203 generated**); 0 fallback rows; all parse | same file |
| Wall time | 364.6 s (sub002 scoring 361.0; asset load 2.7; retrieval 0.6, ≈ 1.5 ms per query; scoring < 0.1; merge + write < 0.1) | 279 s |
| Peak memory | 2.94 GB | 2.89 GB working set (3.86 GB commit) |
| Disk | — | 0 temp bytes; 0.45 MB written; inputs byte-for-byte unchanged |
| RDKit / network / subprocess | — | none used (RDKit imports, sockets and subprocess blocked; isolated interpreter) |
| `submission.csv` sha256 | `9411ad12…` | **byte-identical** |

Bundle: 299 MB (sub002 assets 66 MB + generated asset 247 MB). Kaggle run time is an estimate, not a measurement: sub002 ran about 1.5× slower
on Kaggle than locally.

## Reproduction
```
python scripts/build_generated_asset.py --workers 6
python experiments/exp13/asset_audit.py
python experiments/exp13/equivalence.py --official
python scripts/build_sub004_bundle.py
python scripts/make_submission4.py --name sub004_exp12
python scripts/build_kaggle_bundle.py --user <kaggle-user> --system v4
python scripts/simulate_kaggle_run.py --notebook kaggle/casmi_submission_v4.py --input <sim input dir> --working <empty dir> --report <json>
```

## Limitations
- μ_g = 0 was verified on the validation sets; the run on the local test.parquet was made only at μ_g = 1.0.
- The simulator blocks network, RDKit and subprocesses and isolates the interpreter, but does not sandbox file reads; the notebook opens
  only paths under its input and working roots by construction (`find_one`).
- exp12's scientific caveats still apply (grid edge, class-2 crowding, simulated class 3). This deployment changes none of them.

# Experiment registry

Never edit a finished experiment's config or results. Changes go into a new experiment that names its parent.
The metric is the official MRR@25 (ported scorer, RDKit 2026.03.3). Splits are `splits_v1` unless stated.

| ID | Parent | What | np_class1 | p1_random | p1_nplike | p2_nplike | Status / decision |
|---|---|---|---:|---:|---:|---:|---|
| exp01 | — | Mass + adduct window 10 ppm, random rank | 0.332 | 0 | 0 | 0 | Floor |
| exp01 | — | Mass + adduct window 10 ppm, mass rank | 0.421 | 0 | 0 | 0 | Retain the 10 ppm candidate stage |
| exp01 | — | popularity rank | ~~0.922~~ | — | — | — | **Invalid: leak** (held-out rows counted) |
| exp01b | exp01 | popularity counted over the reference only | 0.867 | (0) | (0) | (0) | Retain as a feature. Inflated by np_class1's selection of common compounds |

The novel sets are 0 for any train-only candidate pool, by construction. They need an external structure DB.

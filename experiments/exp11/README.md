# exp11: class-3 diagnostic — how big is the out-of-database share, and could neighbour-based candidate generation reach it?

**Status: done. Pre-registered verdict: "build" (C3 small-edit share 44.3% ≥ 30%; 35.4% also match a listed modification ≥ half).
Caveat that limits it: C3 is 91% GNPS, and in the test domain (post-hoc, np_class2) the shares are lower — 32.4% and 24.4% — i.e. at the
threshold, not clearly above it. Candidate generation is worth a prototype, judged on a test-domain set, not a full build.**

- Design (pre-registered): `config.json`. Code: `run.py`; post-hoc check: `posthoc_np_class2.py` (written after seeing the results).
- `src/casmi/pipeline2.py` now also returns each molecule's top-10 neighbour structures (`nb_struct`), diagnostics only.
  The sub002 ranking is unchanged: re-scored pc_gap, rare_np_class2 and np_class2 reproduce exp10's sub002 rankings exactly.
- Runtime 2,162 s (+ ~10 min post-hoc), peak 2.5 GB. Official keys were computed for 418,047 same-composition window candidates to decide reachability.

## Q1: leaderboard mixture (public LB: sub001 0.144, sub002 0.237, sub003 0.225)

| Hidden class-1 MRR | Hidden COCONUT class-2 MRR | Class-1 share | COCONUT class-2 share | Unreached (class 3, PubChem-only, or misranked) |
|---:|---:|---:|---:|---:|
| 0.9 | 0.4 / 0.3 | 0.16 | 0.24 / 0.32 | **0.60 / 0.52** |
| 0.75 | 0.4 / 0.3 | 0.19 | 0.24 / 0.32 | **0.57 / 0.49** |
| 0.6 | 0.4 / 0.3 | 0.24 | 0.24 / 0.33 | **0.52 / 0.43** |

sub003 adds no detectable PubChem-only share, so **roughly 43–60% of the public test is beyond database retrieval as built** — most plausibly class 3.

## Populations (training analogues)

| Population | Definition | n |
|---|---|---:|
| **C3** (class-3 analogue) | pc_gap answers not in the PubChem pool by fast key, not reachable by official key among COCONUT or same-composition PubChem window candidates, own NP ≥ −0.5 | **226** |
| C2p | pc_gap answers in the PubChem pool | 187 |
| C2c | rare_np_class2 (answers in COCONUT) | 500 |
| excluded | pc_gap with own NP < −0.5 (absence from stored PubChem keys uninformative) / reachable only by official key (tautomers) | 50 / 13 |

## Q2–Q3: how close is the answer to its top-10 spectral neighbours?

| Measure | **C3** | C2p | C2c | np_class2 (post-hoc, test domain) |
|---|---:|---:|---:|---:|
| Max Tanimoto to a neighbour, median | 0.70 | 0.70 | 0.51 | 0.54 |
| Max Tanimoto ≥ 0.7 | 52% | 50% | 35% | 32% |
| Min edit size (heavy atoms outside MCS), quartiles | 2 / 6 / 14 | 3 / 14 / 25 | 3 / 16 / 28 | 3 / 11 / 22 |
| Edit ≤ 2 | 30.1% | 24.1% | 20.2% | 24.0% |
| **Edit ≤ 4 ("one small edit")** | **44.3%** | 31.6% | 29.0% | **32.4%** |
| Edit ≤ 8 | 59.7% | 38.5% | 38.4% | 42.4% |
| Answer ⊂ neighbour or neighbour ⊂ answer | 40.3% | 28.9% | 24.8% | 40.0% |
| **Small edit and a listed mass-delta modification** | **35.4%** | 26.2% | 23.8% | **24.4%** |
| Molecules with ≥ 1 MCS timeout (edit = upper bound) | 88 | 42 | 184 | 71 |

Most frequent modifications for C3: methyl (CH2), C2H4, reduction (H2), H2O, hydroxyl (O), glycine conjugate, hexose. MCS timeouts make edit sizes
upper bounds, so the small-edit shares are conservative.

**By library (share with edit ≤ 4):** C3 — GNPS 47% (n = 205), spectraverse 21% (19); C2c — GNPS 41%, massbank 22%, spectraverse 20%,
pluskal 17%, RIKEN 4%. The high C3 value is largely a GNPS effect: combinatorial "synthetic NP" libraries whose siblings sit in the reference.
This is the same population bias that made exp10's pc_gap gain fail to transfer to the leaderboard (sub003).

## Decision

- Pre-registered rule: **build** (44.3% ≥ 30%; 35.4% ≥ 22.2%).
- External validity: on the test domain (np_class2, post-hoc) the same measures give 32.4% / 24.4% — just over / under the two conditions.
  Reachability is also an upper bound: a generator must produce the answer *and* rank it among its siblings (in-pool MRR for PubChem
  candidates was ~0.34).
- Rough value if it works: unreached share 0.43–0.60 × reachable 0.25–0.35 × in-pool MRR 0.2–0.35 ≈ **+0.02 to +0.07 LB**, highly uncertain.
- **Recommendation:** a pre-registered prototype (rule-based edits of the top-10 neighbours: the listed modifications), evaluated on a
  *test-domain* class-3 analogue — np_class2 with the answer removed from every candidate database — before any submission. Not a full build.

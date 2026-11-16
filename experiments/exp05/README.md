# exp05: sub002 system (class-1 matching + COCONUT analog transfer), λ selection

**Status: done. Selected λ = 1.5 under the pre-registered objective. Two caveats below: λ sits at the edge of the grid, and the objective under-weights the cost to natural-product class 1.**

- Design (pre-registered): `config.json`. Code: `src/casmi/pipeline2.py` (numpy + pyarrow only), `scripts/build_submission_assets.py`.
- splits_v4. Runtime 1,772 s, of which about 4.5 min per set is reference loading plus about 8 min of official scoring. Peak 1.9 GB.
- Scored candidates are cached in `data/processed/exp05_scored_<set>.pkl` (not tracked).

## Results (MRR@25; official scorer equals the key-based ranks for the selected λ)

| λ | e180_class1 | np_class1 | rare_np_class2 | np_class2 | Objective 0.2·e180 + 0.8·rare |
|---|---:|---:|---:|---:|---:|
| class-1 only (λ = 0) | 0.899 | 0.910 | 0.129 | 0.080 | 0.283 |
| 0.5 | 0.895 | 0.910 | 0.288 | 0.277 | 0.409 |
| 0.75 | 0.895 | 0.907 | 0.320 | 0.323 | 0.435 |
| 1.0 | 0.895 | 0.899 | 0.352 | 0.372 | 0.460 |
| 1.25 | 0.893 | 0.874 | 0.380 | 0.416 | 0.482 |
| **1.5 (selected)** | **0.891** | **0.830** | **0.399** | **0.448** | **0.497** |

At λ = 1.5: recall@1 is 0.834 / 0.756 / 0.270 / 0.308, recall@25 is 0.98 / 0.96 / 0.76 / 0.87, and recall@pool is 1.0 / 1.0 / 0.936 / 0.964.
The class-2 numbers match exp04/exp04b (0.400 / 0.498 at λ = ∞ in effect), so the merge reproduces the stand-alone class-2 ranker.

## Caveats (stated, not fixed after the fact)

1. **λ = 1.5 is the largest value in the grid**, and the objective is still rising. Any better λ lies outside what was tested. A follow-up (exp05b,
   pre-registered grid {1.5, 2, 3, 5}) is needed before claiming λ is tuned.
2. **e180_class1 under-states the cost of λ for natural-product class 1.** Drug-like e180 molecules have few COCONUT isobars, so
   raising λ barely affects them (0.899 → 0.891). np_class1 (natural products, the test's domain) drops from 0.910 to 0.830. With np_class1 in place of
   e180 in the objective, λ = 1.0–1.5 are nearly tied (0.461 / 0.479 / 0.485). np_class1 is "common compounds", and COCONUT isobars are
   plentiful in that space. So the realistic class-1 cost is somewhere between the two.
3. Classes are weighted 0.2 / 0.8 from the sub001 leaderboard. Class 3 (novel, in neither database) still scores 0 and isn't represented.

## Expected leaderboard effect (rough)

class-1 share ~16–24% × ~0.83–0.89, plus class-2 share × ~0.4 × COCONUT coverage. If half the test set is class 2 and reachable in COCONUT, that's
roughly 0.15–0.2 + 0.2 ≈ 0.3–0.4, against 0.144 for sub001. The real gain depends on how many class-2 molecules are COCONUT-only, as opposed to PubChem-only.

## Submission

`submissions/sub002_exp05`: 400 rows, 10,000 guesses (4,756 COCONUT), all of which parse under RDKit 2026.03.3. 19 within-row duplicate scoring keys
(tautomers deduplicated only by fast key) waste a rank but are allowed. Local runtime 404 s. The notebook dry run on simulated `/kaggle/input`
was byte-identical (sha256 6731a5e8…) and took 337 s.

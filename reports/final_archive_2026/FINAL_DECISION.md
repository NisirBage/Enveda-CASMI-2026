# Final decision record

> **Updated 2026-12-04:** the second selection is now **sub007**, replacing sub005; sub006 stays primary. See `ADDENDUM_2026-12-04.md`.
>
> **Updated 2026-12-06:** final selection is now **sub009 (primary) + sub006 (second)**. See `ADDENDUM_2026-12-06.md`.

- **Primary submission: sub006** (`submissions/sub006_exp18/`) — sub002's candidates re-ranked by exp18's learned pairwise model.
- **Backup submission: sub005** (`submissions/sub005_exp16b/`) — sub002's candidates re-ranked by sub002 score + 0.5 × fragment-explanation score (exp16b).
- **Experimental development is frozen.**

## Basis
1. **sub006 was selected on exp18's validation evidence**, in particular the pre-registered primary set E3 P050 (fresh, family-disjoint,
   300 molecules): +0.037 ± 0.014 over sub005 (2.6 paired SE). Supporting: E3 P070 +0.023 ± 0.014 (not significant on its own);
   known-compound guards E4 +0.004, np_class1 +0.032, e180_class1 +0.004 (np_class1 and e180_class1 are reused guards, not fresh tests).
   Source: `experiments/exp18/README.md`, `experiments/exp18/results.json`.
2. **The public leaderboard does not show sub006 to be better.** sub006 0.285 vs sub005 0.284: +0.001, far inside the estimated paired
   noise of a public-leaderboard difference (≈ 0.015–0.020; `experiments/exp14/README.md`). Source: `submissions/REGISTRY.md`.
3. **sub005 remains a credible fallback.** It is simpler (one fixed rule, no learned coefficients), it passed its own pre-registered
   decision (exp16b: fresh E2 P050 +0.060 ± 0.015 over sub002), and its gain over sub002 was observed on the leaderboard (0.284 vs 0.237,
   +0.047, about 2–3 paired SD). Source: `experiments/exp16b/README.md`, `submissions/REGISTRY.md`.
4. **Both are verified deployments.** sub006 reproduces exp18 exactly on 5 evaluation sets (`experiments/exp19/README.md`); sub005
   reproduces exp16b exactly on 9 sets (`experiments/exp17/README.md`). For each, the local, simulated-offline and Kaggle outputs are
   byte-identical (sub006 `8cc705e2…`, sub005 `b4b14ef8…`; recomputed in `ARTIFACT_MANIFEST.md`).

## Not claimed
- That sub006 outperforms sub005 on the leaderboard.
- That either system identifies molecules absent from the training and COCONUT candidate pools (class 3).

Prior audit: `reports/FINAL_MODEL_SELECTION.md` (commit `09ebaf4`).

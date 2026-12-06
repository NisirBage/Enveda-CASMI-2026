# exp29: contrastive spectrum-molecule embedding (JESTR-style) on top of sub009 — rule met

Pre-registration: `config.json` (sha256 a56cd7dd…), written 2026-12-06 before any training or scoring. Baseline: sub009 (exp26 arm A).
E10 is used for the second time (disclosed in the config), with a 3 SE bar.

## Model (Rachel L40, job 31458; `hpc/train_contrastive_torch.py`, `hpc/configs/exp29_C1.json`)
- **Spectrum tower:** V3_deep's three hidden layers, then a projection to 512. **Molecule tower:** Morgan-2048 → 2048 → 512.
- **Training:** symmetric InfoNCE with mass-local hard negatives, 12 epochs at about 40–75 s each. Smoke test: job 31457.
- **Epoch selection** (pre-registered: lowest monitor loss) picked **epoch 1** (monitor loss 2.867, retrieval accuracy 0.467).
  - Later epochs had higher monitor loss but better accuracy (0.497 at epoch 12), because the learned temperature kept growing
    (scale 21 → 66): overconfidence on wrong pairs.
  - The rule was applied as written. A later-epoch model was not evaluated.
- **numpy vs torch:** max abs embedding difference 9.7e-08. `ce_model.npz` sha256 a32cf5a9c8e8….
- **Note:** the encoding width is 2,917 (the config says 2,918: a typo carried from older docs). It is the same encoding everywhere.

## Training-set CV (`cv.json`, `cv.log`)
- sub009 on the same folds: class 1 0.8580, class 2 0.3493.
- exp29 at L2 1 / 10 / 100 / 1000: class 1 0.8636 / 0.8636 / 0.8635 / 0.8655; class 2 0.3604 / 0.3605 / 0.3609 / 0.3624.
- All L2 qualify; **L2 1000** was selected.
- The first CV attempt failed on a loader error before any number was computed. Its logs are kept as `cv_attempt1_loader_error.*`.

## E10 and class-1 guards (`results.json`, `per_molecule.csv`, `eval.log`)
sub009's ranks here equal exp26 arm A on every set. Paired SEs are clustered by molecule.

| Set | n | sub009 | exp29 | Gain ± SE (z) |
|---|---|---|---|---|
| **E10 P050** | 2000 | 0.5160 | 0.5469 | **+0.0310 ± 0.0053 (5.87)** |
| E10 P070 | 2000 | 0.5252 | 0.5503 | +0.0250 ± 0.0051 |
| E10 np05 (descriptive) | 690 | 0.4761 | 0.5117 | +0.0356 ± 0.0091 |
| E9 | 300 | 0.8416 | 0.8517 | +0.0101 ± 0.0072 |
| np_class1 | 250 | 0.8460 | 0.8581 | +0.0120 ± 0.0100 |
| e180_class1 | 500 | 0.9239 | 0.9173 | −0.0066 ± 0.0047 |
| class 1 pooled | 1050 | 0.8818 | 0.8844 | +0.0026 ± 0.0039 |
| mixture 0.16/0.25 | | | | +0.0082 ± 0.0015 |

**Decision: rule met.**
- E10 P050 z 5.87 > 3.
- E10 P070 is a gain.
- Class-1 losses ≤ 0.01: e180_class1 loses 0.0066; E9 and np_class1 gain.

This makes exp29 a submission candidate (sub010, deployed as exp27 was).

## Notes (not decisive)
- **The cosine score dominates the reranker** (weight 1.48). The fingerprint Tanimoto weight turns slightly negative (−0.11): the
  embedding largely replaces the predicted-fingerprint features.
- **The gain is larger on the more NP-like subset** (np05 +0.036), unlike exp26's fingerprint gain.
- **E10 is a second look:** the selection used only training-set CV, but E10 had already been used once (exp26).

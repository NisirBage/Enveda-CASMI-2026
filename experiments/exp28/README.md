# exp28: gated reranker, feasibility only (not run)

**Idea:** choose per query between exp26's arm A weights (sub009) and arm B's (with E8), using a class-1 likelihood signal. The aim
was to keep B's extra class-2 gain without its class-1 loss.

**Feasibility** (`feasibility.py`, `feasibility.json`; counts only, no outcomes):
- After E10, only **304** fresh COCONUT class-2 molecules remain that are family-disjoint from every previous answer. That is with
  exp25's pool rules and NP ≥ 0; 125 of them have NP ≥ 0.5 and none NP ≥ 1.
- None of the 304 were blocked from V3_deep's fingerprint training. A fresh test would therefore need V3 retrained with their
  families blocked.
- **Power:** the gate's best case is B's extra class-2 gain on E10 (+0.003 on P050). With 304 molecules (SE about 0.004–0.006) a
  pre-registered test could not resolve it.

**Decision (user, 2026-12-06):** not run. Development is closed with the final pair **sub009 + sub006**.

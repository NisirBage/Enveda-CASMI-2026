"""exp25 diagnostic (exploratory, not pre-registered as a decision): why is class-1 CV MRR ~0.015 below sub006 in exp25 when it was
~0.003 below in exp22/23 on the same 1,800 class-1 queries?

Factors (full grid), CV only, on reranker training sets only. E10, E9, np_class1 and e180_class1 are not loaded.
  fp     : exp22, exp23 (cached features), V1_small, V2_wide, V3_deep (exp25 caches)
  train  : exp22's 14 sets  |  + E8_P050, E8_P070 (exp25)
  folds  : sha1(seed:exp22_fold:key) | sha1(seed:exp25_fold:key)
  L2     : 1, 1000
CV MRR is always reported on the queries of that training set (class 1: same 1,800 in both; class 2: 3,300 or 4,202).
Also: per class-1 set breakdown, and sanity checks that the base 11 features of the class-1 sets are identical across caches.
Run: .venv/Scripts/python experiments/exp25/diag_c1/run_diag.py
"""
import hashlib, json, os, pickle, sys, time
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from casmi.fpmodel import FEATURES_FP
from casmi.learnrank import load_model
from casmi.pipeline2 import _h
from casmi.rerank_features import PairwiseLogistic

SEED = 20261116
C1 = ["TR1", "G1", "E1", "E4", "E7"]
C2_22 = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070"]
E8 = ["E8_P050", "E8_P070"]
FPS = {"exp22": "data/processed/exp22", "exp23": "data/processed/exp23", "V1_small": "data/processed/exp25/V1_small",
       "V2_wide": "data/processed/exp25/V2_wide", "V3_deep": "data/processed/exp25/V3_deep"}
L2S = [1.0, 1000.0]
t0 = time.time()
LOG = open(os.path.join(HERE, "diag.log"), "a", encoding="utf-8")
def log(s):
    l = f"[{time.time()-t0:7.1f}s] {s}"; print(l, flush=True); LOG.write(l + "\n"); LOG.flush()
h = lambda s: int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")
rr = lambda r: 1.0 / r if r and r <= 25 else 0.0

st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
iks = {}
for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
    iks.setdefault(k, set()).add(i)
del st
m18 = load_model("experiments/exp18/model.json")

def positive(items, mid):
    for i, (_, _, kind, ident, _) in enumerate(items):
        if (kind == "train" and ident == mid) or (kind != "train" and ident in iks.get(mid, ())):
            return i
    return None

def keyrank(items, mid, scores, p_):
    if p_ is None:
        return None
    order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))
    return order.index(p_) + 1

out = {"grid": [], "sanity": {}, "per_set": {}}
base_ref = None
for fp, d in FPS.items():
    F = {n: pickle.load(open(f"{d}/features_{n}.pkl", "rb")) for n in C1 + C2_22 + E8}
    # sanity: class-1 base features identical to the first cache
    sig = {n: hashlib.sha1(b"".join(np.ascontiguousarray(F[n][m][2]).tobytes() for m in sorted(F[n]))).hexdigest()[:12] for n in C1 + C2_22 + E8}
    if base_ref is None:
        base_ref = sig
    out["sanity"][fp] = {"base_identical_to_exp22": {n: sig[n] == base_ref[n] for n in sig},
                         "fp_cols_nonzero_frac_c1": float(np.mean([np.any(F[n][m][1][:, 11:] != 0) for n in C1 for m in F[n] if len(F[n][m][1])]))}
    log(f"{fp}: loaded; base identical {all(out['sanity'][fp]['base_identical_to_exp22'].values())}")
    pos, base_rr = {}, {}
    for n in F:
        for m in F[n]:
            items = F[n][m][0]
            pos[(n, m)] = positive(items, m)
            base_rr[(n, m)] = rr(keyrank(items, m, m18.score(F[n][m][2]) if len(items) else np.zeros(0), pos[(n, m)]))
    for train_name, sets in (("exp22_14", C1 + C2_22), ("exp25_16", C1 + C2_22 + E8)):
        tq = [(n, m) for n in sets for m in sorted(F[n])]
        for fold_name in ("exp22_fold", "exp25_fold"):
            fold = {q: h(f"{SEED}:{fold_name}:{q[1]}") % 5 for q in tq}
            for l2 in L2S:
                rrm = {}
                for f in range(5):
                    trn = [(F[n][m][1], pos[(n, m)]) for n, m in tq if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1]
                    model = PairwiseLogistic(l2, FEATURES_FP).fit(trn)
                    for q in tq:
                        if fold[q] == f:
                            X = F[q[0]][q[1]][1]
                            rrm[q] = rr(keyrank(F[q[0]][q[1]][0], q[1], model.score(X) if len(X) else np.zeros(0), pos[q]))
                row = {"fp": fp, "train": train_name, "folds": fold_name, "l2": l2}
                for c, cs in (("c1", C1), ("c2", [s for s in sets if s not in C1])):
                    qs = [q for q in tq if q[0] in cs]
                    row[f"cv_{c}"] = float(np.mean([rrm[q] for q in qs]))
                    row[f"sub006_{c}"] = float(np.mean([base_rr[q] for q in qs]))
                    row[f"gap_{c}"] = row[f"cv_{c}"] - row[f"sub006_{c}"]
                row["per_c1_set_gap"] = {n: float(np.mean([rrm[(n, m)] - base_rr[(n, m)] for m in F[n]])) for n in C1}
                out["grid"].append(row)
                log(f"{fp:9s} {train_name} {fold_name} l2={l2:g}: c1 gap {row['gap_c1']:+.4f}  c2 gap {row['gap_c2']:+.4f}  "
                    + " ".join(f"{n}:{v:+.3f}" for n, v in row["per_c1_set_gap"].items()))
    del F
    json.dump(out, open(os.path.join(HERE, "diag.json"), "w"), indent=2)
log("done")

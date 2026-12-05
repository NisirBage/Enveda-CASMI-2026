"""Follow-up to run_diag.py (exploratory): per-set CV gaps (exp25 folds, L2 1000) and full-data reranker weights with/without E8,
for exp23 and V3_deep. Training sets only; E10 and the guards are not loaded."""
import hashlib, json, os, pickle, sys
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
C2 = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070"]
E8 = ["E8_P050", "E8_P070"]
h = lambda s: int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")
rr = lambda r: 1.0 / r if r and r <= 25 else 0.0
st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
iks = {}
for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
    iks.setdefault(k, set()).add(i)
m18 = load_model("experiments/exp18/model.json")
def positive(items, mid):
    for i, (_, _, kind, ident, _) in enumerate(items):
        if (kind == "train" and ident == mid) or (kind != "train" and ident in iks.get(mid, ())):
            return i
def krank(items, mid, s, p):
    if p is None: return None
    return sorted(range(len(items)), key=lambda i: (-s[i], items[i][1], _h(items[i][3], SEED))).index(p) + 1
out = {}
for fp, d in (("exp23", "data/processed/exp23"), ("V3_deep", "data/processed/exp25/V3_deep")):
    F = {n: pickle.load(open(f"{d}/features_{n}.pkl", "rb")) for n in C1 + C2 + E8}
    pos = {(n, m): positive(F[n][m][0], m) for n in F for m in F[n]}
    base = {q: rr(krank(F[q[0]][q[1]][0], q[1], m18.score(F[q[0]][q[1]][2]) if len(F[q[0]][q[1]][0]) else np.zeros(0), pos[q])) for q in pos}
    o = {}
    for tn, sets in (("without_E8", C1 + C2), ("with_E8", C1 + C2 + E8)):
        tq = [(n, m) for n in sets for m in sorted(F[n])]
        fold = {q: h(f"{SEED}:exp25_fold:{q[1]}") % 5 for q in tq}
        rrm = {}
        for f in range(5):
            mdl = PairwiseLogistic(1000.0, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1])
            for q in tq:
                if fold[q] == f:
                    X = F[q[0]][q[1]][1]
                    rrm[q] = rr(krank(F[q[0]][q[1]][0], q[1], mdl.score(X) if len(X) else np.zeros(0), pos[q]))
        full = PairwiseLogistic(1000.0, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
        o[tn] = {"per_set": {n: {"n": len(F[n]), "sub006": float(np.mean([base[(n, m)] for m in F[n]])),
                                 "gap": float(np.mean([rrm[(n, m)] - base[(n, m)] for m in F[n]])),
                                 "answer_in_pool": int(sum(pos[(n, m)] is not None for m in F[n]))} for n in sets},
                 "weights": dict(zip(FEATURES_FP, [round(float(x), 4) for x in full.w]))}
        print(fp, tn, json.dumps(o[tn]["weights"]), flush=True)
        for n, v in o[tn]["per_set"].items():
            print(f"   {n:10s} n={v['n']:4d} in_pool={v['answer_in_pool']:4d} sub006={v['sub006']:.4f} gap={v['gap']:+.4f}", flush=True)
    out[fp] = o
json.dump(out, open(os.path.join(HERE, "mechanism.json"), "w"), indent=2)

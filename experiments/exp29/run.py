"""exp29: contrastive spectrum-molecule embedding (exp29_C1, Rachel) as two extra reranker features on top of sub009. See config.json.

  .venv/Scripts/python experiments/exp29/run.py --stage features  -> data/processed/exp29/features_{set}.pkl (16 features; sha-tagged)
  .venv/Scripts/python experiments/exp29/run.py --stage cv        -> cv.json (training sets only: L2 choice and qualification vs sub009)
  .venv/Scripts/python experiments/exp29/run.py --stage eval      -> results.json, model.json, per_molecule.csv (E10 + class 1, once)
Reuses exp25's scored sets and V3_deep feature caches (sha-checked) and exp26's arm-A model (= sub009) read-only.
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
_s = importlib.util.spec_from_file_location("e25", os.path.join(ROOT, "experiments", "exp25", "run.py"))
e25 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(e25)  # src/ and exp05/ on sys.path
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
ZB = 3.0
L2S = [1.0, 10.0, 100.0, 1000.0]
C1_TRAIN = ["TR1", "G1", "E1", "E4", "E7"]
C2_TRAIN = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070"]
TRAIN = C1_TRAIN + C2_TRAIN
C1_EVAL = ["E9", "np_class1", "e180_class1"]
EVAL = ["E10_P050", "E10_P070", "E10_np05"] + C1_EVAL
ALL = TRAIN + ["E10_P050", "E10_P070"] + C1_EVAL
V3 = "data/processed/exp25/V3_deep"
V3_SHA = "dc3719b13aec1febbe23de5c54ef938332fc4fbfc4be4c7da8860bc7389e5ec8"
CE = "data/processed/exp29/C1/ce_model.npz"
CACHE = "data/processed/exp29"
SUB009 = "experiments/exp26/model_A_noE8.json"
rr = e25.rr


def _comp(smi):
    from casmi.identity import heavy_atom_composition
    try:
        return heavy_atom_composition(smi)
    except Exception:
        return None


def _official(smi):
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        return canonicalize_smiles_to_ik14(smi)
    except Exception:
        return None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def stage_features(log):
    from casmi.cembed import CEModel, ce_features
    from casmi.fpmodel import encode
    from casmi.pipeline2 import _fp_matrix
    tj = json.load(open(os.path.join(os.path.dirname(CE), "training.json")))
    ce_sha = sha(CE)
    if ce_sha != tj["ce_model_sha256"] or tj["numpy_torch_max_abs_diff"] >= 1e-4:
        raise SystemExit("ce_model.npz does not match training.json or failed the numpy check")
    if tj["config"]["init_spec_sha256"] != V3_SHA or sha(f"{V3}/fp_model.npz") != V3_SHA:
        raise SystemExit("V3_deep weights differ")
    S, _, _ = e25.scored_sets(log, compute=False)
    St = {n: np.load(f"{e25.C22}/store_{n}.npy", mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode")}
    off, smz, sw = np.asarray(St["off"]), St["mz"], St["w"]
    spmz, spos, sac = np.asarray(St["pmz"]), np.asarray(St["pos"]), np.asarray(St["acode"]).astype(np.int64)
    smap = pq.read_table(f"{e25.ASSETS}/structure_map.parquet", columns=["normalized_smiles", "fp"])
    tfp = dict(zip(smap["normalized_smiles"].to_pylist(), _fp_matrix(smap["fp"])))
    coc = pq.read_table(f"{e25.ASSETS}/coconut.parquet", columns=["smiles", "fp"])
    cfp = dict(zip(coc["smiles"].to_pylist(), _fp_matrix(coc["fp"])))
    del smap, coc

    def cand_fp(items):
        out = np.zeros((len(items), 256), np.uint8)
        for i, (_, _, kind, _, smi) in enumerate(items):
            v = (tfp if kind == "train" else cfp).get(smi)
            if v is not None:
                out[i] = v
        return np.unpackbits(out, axis=1).astype(np.float32)

    cem = CEModel.load(CE)
    os.makedirs(CACHE, exist_ok=True)
    for n in ALL:
        p = os.path.join(CACHE, f"features_{n}.pkl")
        if os.path.exists(p) and open(p + ".tag").read().strip() == ce_sha:
            continue
        p3 = f"{V3}/features_{n}.pkl"
        if open(p3 + ".tag").read().strip() != V3_SHA:
            raise SystemExit(f"stale V3 cache {p3}")
        F3 = pickle.load(open(p3, "rb"))
        byq = {}
        for r, k in S[n][1].items():
            byq.setdefault(k, []).append(int(r))
        out = {}
        for mid, (items, X14, X11, nospec) in F3.items():
            rs = [r for r in sorted(byq.get(mid, [])) if off[r + 1] > off[r]]
            q = cem.query(encode(off, smz, sw, spmz, spos, sac, np.array(rs, np.int64))) if rs else None
            Xc = ce_features(cem, q, cand_fp(items)) if len(items) else np.zeros((0, 2))
            out[mid] = (items, np.column_stack([X14, Xc]) if len(items) else np.zeros((0, 16)), X14, q is None)
        pickle.dump(out, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        open(p + ".tag", "w").write(ce_sha)
        log(f"features {n}: {len(out)} queries")
    log("features done")


def load_F(names):
    ce_sha = sha(CE)
    F = {}
    for n in names:
        p = os.path.join(CACHE, f"features_{n}.pkl")
        if open(p + ".tag").read().strip() != ce_sha:
            raise SystemExit(f"stale {p}")
        F[n] = pickle.load(open(p, "rb"))
    return F


class Ctx:
    def __init__(self):
        from casmi.fprank import load_model_fp
        st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
        self.iks = {}
        for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
            self.iks.setdefault(k, set()).add(i)
        self.m009 = load_model_fp(SUB009)

    def positive(self, items, mid):
        for i, (_, _, kind, ident, _) in enumerate(items):
            if (kind == "train" and ident == mid) or (kind != "train" and ident in self.iks.get(mid, ())):
                return i
        return None

    @staticmethod
    def order_of(items, scores):
        from casmi.pipeline2 import _h
        return sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))

    def keyrank(self, items, mid, scores, p_):
        return None if p_ is None else self.order_of(items, scores).index(p_) + 1

    def s009(self, X14):
        return self.m009.score(X14) if len(X14) else np.zeros(0)


def stage_cv(log):
    from casmi.cembed import FEATURES_CE
    from casmi.fpmodel import FEATURES_FP
    from casmi.rerank_features import PairwiseLogistic
    cx = Ctx()
    F = load_F(TRAIN)
    tq = [(n, m) for n in TRAIN for m in sorted(F[n])]
    fold = {q: e25.h(f"{SEED}:exp29_fold:{q[1]}") % 5 for q in tq}
    pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}

    def cv_rr(col, names, l2):
        rrm = {}
        for f in range(5):
            mdl = PairwiseLogistic(l2, names).fit([(F[n][m][col], pos[(n, m)]) for n, m in tq
                                                    if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][col]) > 1])
            for q in tq:
                if fold[q] == f:
                    X = F[q[0]][q[1]][col]
                    rrm[q] = rr(cx.keyrank(F[q[0]][q[1]][0], q[1], mdl.score(X) if len(X) else np.zeros(0), pos[q]))
        return rrm

    def by_class(rrm):
        return {c: float(np.mean([rrm[q] for q in tq if (q[0] in C1_TRAIN) == (c == "c1")])) for c in ("c1", "c2")}
    base = by_class(cv_rr(2, FEATURES_FP, 1000.0))  # sub009's features at its L2, same folds
    log(f"sub009 CV (14 features, L2 1000): {json.dumps({k: round(v, 4) for k, v in base.items()})}")
    cv = {}
    for l2 in L2S:
        r = by_class(cv_rr(1, FEATURES_CE, l2))
        cv[str(l2)] = {"cv_c1_mrr": r["c1"], "cv_c2_mrr": r["c2"], "sub009_c1_mrr": base["c1"], "sub009_c2_mrr": base["c2"]}
        log(f"exp29 l2={l2:g}: " + json.dumps({k: round(v, 4) for k, v in cv[str(l2)].items()}))
    qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= base["c1"] - 0.01 and cv[str(l2)]["cv_c2_mrr"] >= base["c2"] - 0.01]
    sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_mrr"], l2)) if qual else None
    out = {"config_sha256": sha(os.path.join(HERE, "config.json")), "ce_model_sha256": sha(CE), "sub009_cv": base, "cv": cv,
           "qualifying_l2": qual, "selected_l2": sel}
    json.dump(out, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    log(f"qualifying {qual}; selected {sel}")


def cluster_se(d, groups):
    d = np.asarray(d, float)
    mu = d.mean()
    sums = {}
    for x, g in zip(d, groups):
        sums[g] = sums.get(g, 0.0) + (x - mu)
    G = len(sums)
    return float(math.sqrt(G / (G - 1) * sum(s * s for s in sums.values())) / len(d))


def stage_eval(log, workers):
    from casmi.cembed import FEATURES_CE
    from casmi.pipeline2 import MAX_GUESSES
    from casmi.rerank_features import PairwiseLogistic
    cvj = json.load(open(os.path.join(HERE, "cv.json")))
    res = {"config_sha256": sha(os.path.join(HERE, "config.json")), "cv_json_sha256": sha(os.path.join(HERE, "cv.json")),
           "ce_model_sha256": sha(CE), "selected_l2": cvj["selected_l2"]}
    if cvj["selected_l2"] is None:
        res["decision"] = {"rule_met": False, "reason": "no qualifying L2 in CV (null); E10 not evaluated"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)
        log("null: no qualifying L2")
        return
    cx = Ctx()
    S, leak, s25 = e25.scored_sets(log, compute=False)
    res["leakage"] = {k: v for k, v in leak.items() if k.startswith("E10")}
    F = load_F(TRAIN + ["E10_P050", "E10_P070"] + C1_EVAL)
    np05 = set(s25["E10"]["np05_answers"])
    F["E10_np05"] = {m: x for m, x in F["E10_P050"].items() if m in np05}
    S["E10_np05"] = S["E10_P050"]
    tq = [(n, m) for n in TRAIN for m in sorted(F[n])]
    pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    mdl = PairwiseLogistic(cvj["selected_l2"], FEATURES_CE).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq
                                                                  if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
    json.dump(mdl.to_dict(), open(os.path.join(HERE, "model.json"), "w"), indent=2)
    res["weights"] = dict(zip(FEATURES_CE, [round(float(x), 4) for x in mdl.w]))
    log(f"model l2={cvj['selected_l2']:g} weights {json.dumps(res['weights'])}")

    def ranked_list(n, mid, items, scores):
        d = S[n][0][mid]
        out = [(items[i][2], items[i][3], items[i][4]) for i in cx.order_of(items, scores)[:MAX_GUESSES]]
        have = {x[1] for x in out}
        for k, smi in d["pad"]:
            if len(out) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                out.append(("train", k, smi))
        return out
    M = {}
    for n in EVAL:
        M[(n, "sub009")] = {mid: ranked_list(n, mid, it, cx.s009(X14)) for mid, (it, X, X14, _) in F[n].items()}
        M[(n, "exp29")] = {mid: ranked_list(n, mid, it, mdl.score(X) if len(X) else np.zeros(0)) for mid, (it, X, X14, _) in F[n].items()}
    # sub009 here must equal exp26 arm A (= deployed sub009, exp27)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = "data/processed/exp25/official_keys.json"
    okeys = json.load(open(okp))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    ans = {mid: rep.get(mid) for n in EVAL for mid in F[n]}
    with Pool(workers) as pool:
        acomp = dict(zip(ans, pool.map(_comp, list(ans.values()))))
        cand = sorted({smi for mm in M.values() for lst in mm.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for (n, _), mm in M.items() for mid, lst in mm.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(os.path.join(CACHE, "official_keys.json"), "w"))
    log(f"official keys computed for {len(need):,} new same-composition candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    RR = {k: {m: rr(rank(lst, m)) for m, lst in mm.items()} for k, mm in M.items()}
    ref = {(r["set"], r["scoring_ik14"]): float(r["rr_A_noE8"]) for r in csv.DictReader(open("experiments/exp26/per_molecule.csv", encoding="utf-8"))}
    res["sub009_equals_exp26_armA"] = {n: all(RR[(n, "sub009")][m] == ref[(n, m)] for m in F[n]) for n in EVAL}
    log("sub009 == exp26 arm A: " + json.dumps(res["sub009_equals_exp26_armA"]))

    def summ(names):
        qs = [(n, m) for n in names for m in sorted(F[n])]
        d = np.array([RR[(n, "exp29")][m] - RR[(n, "sub009")][m] for n, m in qs])
        se = cluster_se(d, [m for _, m in qs])
        return {"n": len(qs), "sub009": float(np.mean([RR[(n, "sub009")][m] for n, m in qs])),
                "exp29": float(np.mean([RR[(n, "exp29")][m] for n, m in qs])), "gain": float(d.mean()), "se": se,
                "z": float(d.mean() / se) if se > 0 else None, "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    t = {n: summ([n]) for n in EVAL}
    t["class1_pooled"] = summ(C1_EVAL)
    t["mixture"] = {"gain": 0.16 * t["class1_pooled"]["gain"] + 0.25 * t["E10_P050"]["gain"],
                    "se": math.sqrt((0.16 * t["class1_pooled"]["se"]) ** 2 + (0.25 * t["E10_P050"]["se"]) ** 2)}
    for n in EVAL + ["class1_pooled"]:
        log(f"{n}: " + json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t[n].items()}))
    log(f"mixture {json.dumps({k: round(v, 5) for k, v in t['mixture'].items()})}")
    res["results"] = t
    dec = {"c1_E10_P050_gt_3se": t["E10_P050"]["gain"] > ZB * t["E10_P050"]["se"], "c2_E10_P070_loss_le_0.01": -t["E10_P070"]["gain"] <= 0.01,
           "c3_class1_each_loss_le_0.01": all(-t[n]["gain"] <= 0.01 for n in C1_EVAL)}
    dec["rule_met"] = all(dec.values())
    res["decision"] = dec
    log("decision " + json.dumps(dec))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "rr_sub009", "rr_exp29"])
        for n in EVAL:
            for m in sorted(F[n]):
                w.writerow([n, m, RR[(n, "sub009")][m], RR[(n, "exp29")][m]])
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "cv", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    log(f"exp29 config sha256 {sha(os.path.join(HERE, 'config.json'))}")
    if args.stage == "features":
        stage_features(log)
    elif args.stage == "cv":
        stage_cv(log)
    else:
        stage_eval(log, args.workers)


if __name__ == "__main__":
    main()

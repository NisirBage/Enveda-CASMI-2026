"""exp26: exp25's GPU fingerprint models on E10 with two pre-specified reranker arms (A without E8, B with E8). See config.json.

  .venv/Scripts/python experiments/exp26/run.py --stage cv     -> cv.json (training-set CV only: variant and L2 for both arms)
  .venv/Scripts/python experiments/exp26/run.py --stage eval   -> results.json, models_{A,B}.json, per_molecule.csv (E10 + class 1)
Reuses exp25's scored sets and feature caches read-only (sha-tag checked). Nothing is retrained.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("e25", os.path.join(ROOT, "experiments", "exp25", "run.py"))
e25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e25)  # puts src/ and exp05/ on sys.path
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
S1, S2 = CFG["class_shares"]["class1"], CFG["class_shares"]["coconut_class2"]
ZB = 2.24
L2S = [1.0, 10.0, 100.0, 1000.0]
VARIANTS = ["V1_small", "V2_wide", "V3_deep"]
C1_TRAIN = ["TR1", "G1", "E1", "E4", "E7"]
C2_TRAIN = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070"]
ARMS = {"A_noE8": C1_TRAIN + C2_TRAIN, "B_withE8": C1_TRAIN + C2_TRAIN + ["E8_P050", "E8_P070"]}
C1_EVAL = ["E9", "np_class1", "e180_class1"]
EVAL = ["E10_P050", "E10_P070", "E10_np05"] + C1_EVAL
CACHE = "data/processed/exp25"
SHA = {"V1_small": "2882e47b59b4", "V2_wide": "8eb1009a2cf6", "V3_deep": "dc3719b13aec"}
rr = e25.rr


def _comp(smi):  # module-level here so Windows spawn workers can import it (e25 is not importable by name)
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


def load_features(v, names):
    from casmi.fpmodel import FEATURES_FP  # noqa
    sha = hashlib.sha256(open(os.path.join(CACHE, v, "fp_model.npz"), "rb").read()).hexdigest()
    if not sha.startswith(SHA[v]):
        raise RuntimeError(f"{v} model sha {sha[:12]} != pre-registered {SHA[v]}")
    F = {}
    for n in names:
        p = os.path.join(CACHE, v, f"features_{n}.pkl")
        if open(p + ".tag").read().strip() != sha:
            raise RuntimeError(f"stale feature cache {p}")
        F[n] = pickle.load(open(p, "rb"))
    return F, sha


class Ctx:
    def __init__(self):
        from casmi.learnrank import load_model
        st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
        self.iks = {}
        for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
            self.iks.setdefault(k, set()).add(i)
        self.m18 = load_model("experiments/exp18/model.json")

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

    def sc18(self, X11):
        return self.m18.score(X11) if len(X11) else np.zeros(0)


def cv_table(cx, F, sets, l2, objective):
    from casmi.fpmodel import FEATURES_FP
    from casmi.rerank_features import PairwiseLogistic
    tq = [(n, m) for n in sets for m in sorted(F[n])]
    fold = {q: e25.h(f"{SEED}:exp26_fold:{q[1]}") % 5 for q in tq}
    pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    rrm = {}
    for f in range(5):
        mdl = PairwiseLogistic(l2, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq
                                                    if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1])
        for q in tq:
            if fold[q] == f:
                X = F[q[0]][q[1]][1]
                rrm[q] = rr(cx.keyrank(F[q[0]][q[1]][0], q[1], mdl.score(X) if len(X) else np.zeros(0), pos[q]))
    base = {q: rr(cx.keyrank(F[q[0]][q[1]][0], q[1], cx.sc18(F[q[0]][q[1]][2]), pos[q])) for q in tq}
    row = {}
    for c, cs in (("c1", C1_TRAIN), ("c2", [s for s in sets if s not in C1_TRAIN])):
        qs = [q for q in tq if q[0] in cs]
        row[f"cv_{c}_mrr"] = float(np.mean([rrm[q] for q in qs]))
        row[f"sub006_{c}_mrr"] = float(np.mean([base[q] for q in qs]))
    row["cv_mixture_gap"] = S1 * (row["cv_c1_mrr"] - row["sub006_c1_mrr"]) + S2 * (row["cv_c2_mrr"] - row["sub006_c2_mrr"])
    return row


def stage_cv(log):
    cx = Ctx()
    out = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest(), "A_noE8": {}}
    chosen = None
    for v in VARIANTS:
        F, sha = load_features(v, ARMS["A_noE8"])
        cv = {}
        for l2 in L2S:
            cv[str(l2)] = cv_table(cx, F, ARMS["A_noE8"], l2, "c2")
            log(f"A {v} l2={l2:g}: " + json.dumps({k: round(x, 4) for k, x in cv[str(l2)].items()}))
        qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= cv[str(l2)]["sub006_c1_mrr"] - 0.01
                and cv[str(l2)]["cv_c2_mrr"] >= cv[str(l2)]["sub006_c2_mrr"] - 0.01]
        sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_mrr"], l2)) if qual else None
        out["A_noE8"][v] = {"cv": cv, "qualifying_l2": qual, "selected_l2": sel, "fp_model_sha256": sha,
                            "selected_cv_c2": cv[str(sel)]["cv_c2_mrr"] if sel is not None else None}
        if sel is not None and (chosen is None or out["A_noE8"][v]["selected_cv_c2"] > out["A_noE8"][chosen]["selected_cv_c2"]):
            chosen = v
        del F
    out["A_chosen"] = chosen and {"variant": chosen, "l2": out["A_noE8"][chosen]["selected_l2"]}
    vb = chosen or "V3_deep"
    F, sha = load_features(vb, ARMS["B_withE8"])
    cvb = {}
    for l2 in L2S:
        cvb[str(l2)] = cv_table(cx, F, ARMS["B_withE8"], l2, "mix")
        log(f"B {vb} l2={l2:g}: " + json.dumps({k: round(x, 4) for k, x in cvb[str(l2)].items()}))
    lb = max(L2S, key=lambda l2: (cvb[str(l2)]["cv_mixture_gap"], l2))
    out["B_withE8"] = {"variant": vb, "cv": cvb, "selected_l2": lb}
    out["B_chosen"] = {"variant": vb, "l2": lb}
    json.dump(out, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    log(f"A chosen {json.dumps(out['A_chosen'])}; B chosen {json.dumps(out['B_chosen'])}")


def cluster_se(d, groups):
    """SE of the mean of d, clustered by group (molecule)."""
    d = np.asarray(d, float)
    n = len(d)
    mu = d.mean()
    sums = {}
    for x, g in zip(d, groups):
        sums[g] = sums.get(g, 0.0) + (x - mu)
    G = len(sums)
    return float(math.sqrt(G / (G - 1) * sum(s * s for s in sums.values())) / n)


def stage_eval(log, workers):
    from casmi.fpmodel import FEATURES_FP
    from casmi.fragrank import FragmentAsset
    from casmi.learnrank import rerank_model
    from casmi.pipeline2 import MAX_GUESSES, Config
    from casmi.fragrank import query_spectra
    from casmi.rerank_features import PairwiseLogistic
    from run import query_table  # exp05 helper (on sys.path via exp25)

    cvj = json.load(open(os.path.join(HERE, "cv.json")))
    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest(),
           "cv_json_sha256": hashlib.sha256(open(os.path.join(HERE, "cv.json"), "rb").read()).hexdigest(),
           "A_chosen": cvj["A_chosen"], "B_chosen": cvj["B_chosen"]}
    cx = Ctx()
    S, leak, s25 = e25.scored_sets(log, compute=False)
    res["leakage"] = {k: v for k, v in leak.items() if k.startswith("E10")}
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    np05 = set(s25["E10"]["np05_answers"])
    arms = {}
    if cvj["A_chosen"]:
        arms["A_noE8"] = (cvj["A_chosen"]["variant"], cvj["A_chosen"]["l2"])
    arms["B_withE8"] = (cvj["B_chosen"]["variant"], cvj["B_chosen"]["l2"])
    feats = {}
    for v in sorted({a[0] for a in arms.values()}):
        F, _ = load_features(v, sorted(set(ARMS["B_withE8"]) | {"E10_P050", "E10_P070"} | set(C1_EVAL)))
        F["E10_np05"] = {m: x for m, x in F["E10_P050"].items() if m in np05}
        feats[v] = F
    S["E10_np05"] = S["E10_P050"]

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

    M, models = {}, {}
    for arm, (v, l2) in arms.items():
        F = feats[v]
        tq = [(n, m) for n in ARMS[arm] for m in sorted(F[n])]
        pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}
        mdl = PairwiseLogistic(l2, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
        models[arm] = mdl
        json.dump(mdl.to_dict(), open(os.path.join(HERE, f"model_{arm}.json"), "w"), indent=2)
        res.setdefault("weights", {})[arm] = dict(zip(FEATURES_FP, [round(float(x), 4) for x in mdl.w]))
        log(f"{arm}: {v} l2={l2:g} weights {json.dumps(res['weights'][arm])}")
        for n in EVAL:
            M[(n, arm)] = {mid: ranked_list(n, mid, it, mdl.score(X) if len(X) else np.zeros(0)) for mid, (it, X, X11, _) in F[n].items()}
    F0 = feats[arms["B_withE8"][0]]
    A = FragmentAsset("data/processed/fragments_v1")
    res["sub006_equals_deployed_rerank_model"] = {}
    for n in EVAL:
        M[(n, "sub006")] = {mid: ranked_list(n, mid, it, cx.sc18(X11)) for mid, (it, X, X11, _) in F0[n].items()}
        if n == "E10_np05":
            continue
        rs = sorted(S[n][1])
        qt = query_table(np.array(rs, dtype=np.int64), {r: S[n][1][r] for r in rs})
        ref = rerank_model(S[n][0], query_spectra(qt, Config()), A, e25.LAM, cx.m18, SEED)
        res["sub006_equals_deployed_rerank_model"][n] = all(ref[m] == M[(n, "sub006")][m] for m in ref)
    log("sub006 == deployed: " + json.dumps(res["sub006_equals_deployed_rerank_model"]))
    # official keys (as exp25)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = {}
    for p in ("data/processed/exp10/official_keys.json", "data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json",
              "data/processed/exp15/official_keys.json", "data/processed/exp16/official_keys.json", "data/processed/exp16b/official_keys.json",
              "data/processed/exp18/official_keys.json", "data/processed/exp20/official_keys.json", "data/processed/exp23/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    ans = {mid: rep.get(mid) for n in EVAL for mid in F0[n]}
    with Pool(workers) as pool:
        acomp = dict(zip(ans, pool.map(_comp, list(ans.values()))))
        cand = sorted({smi for mm in M.values() for lst in mm.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for (n, _), mm in M.items() for mid, lst in mm.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(okp, "w"))
    log(f"official keys computed for {len(need):,} same-composition candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    RR = {k: {m: rr(rank(lst, m)) for m, lst in mm.items()} for k, mm in M.items()}
    table, rows_out = {}, []

    def summ(names, a, b):
        qs = [(n, m) for n in names for m in sorted(F0[n])]
        d = np.array([RR[(n, b)][m] - RR[(n, a)][m] for n, m in qs])
        se = cluster_se(d, [m for _, m in qs])
        return {"n": len(qs), a: float(np.mean([RR[(n, a)][m] for n, m in qs])), b: float(np.mean([RR[(n, b)][m] for n, m in qs])),
                "gain": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else None,
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    for arm in arms:
        t = {n: summ([n], "sub006", arm) for n in EVAL}
        t["class1_pooled"] = summ(C1_EVAL, "sub006", arm)
        g1, g2 = t["class1_pooled"], t["E10_P050"]
        t["mixture"] = {"gain": S1 * g1["gain"] + S2 * g2["gain"], "se": math.sqrt((S1 * g1["se"]) ** 2 + (S2 * g2["se"]) ** 2)}
        t["mixture"]["z"] = t["mixture"]["gain"] / t["mixture"]["se"]
        table[arm] = t
        for n in EVAL:
            log(f"{arm} {n}: " + json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t[n].items()}))
        log(f"{arm} class1_pooled: {json.dumps({k: round(x, 5) if isinstance(x, float) else x for k, x in t['class1_pooled'].items()})}; "
            f"mixture {json.dumps({k: round(x, 5) for k, x in t['mixture'].items()})}")
    res["results"] = table
    dec = {}
    if "A_noE8" in table:
        t = table["A_noE8"]
        dec["A"] = {"c1_E10_P050_gt_2.24se": t["E10_P050"]["gain"] > ZB * t["E10_P050"]["se"], "c2_E10_P070_loss_le_0.01": -t["E10_P070"]["gain"] <= 0.01,
                    "c3_class1_each_loss_le_0.01": all(-t[n]["gain"] <= 0.01 for n in C1_EVAL)}
        dec["A"]["met"] = all(dec["A"].values())
    else:
        dec["A"] = {"met": False, "reason": "no qualifying variant in CV"}
    t = table["B_withE8"]
    dec["B"] = {"c1_mixture_gt_2.24se": t["mixture"]["gain"] > ZB * t["mixture"]["se"], "c2_E10_P070_loss_le_0.01": -t["E10_P070"]["gain"] <= 0.01,
                "c3_class1_pooled_loss_le_0.03": -t["class1_pooled"]["gain"] <= 0.03}
    dec["B"]["met"] = all(dec["B"].values())
    if dec["A"]["met"] and dec["B"]["met"]:
        g1, g2 = summ(C1_EVAL, "A_noE8", "B_withE8"), summ(["E10_P050"], "A_noE8", "B_withE8")
        dm = {"gain": S1 * g1["gain"] + S2 * g2["gain"], "se": math.sqrt((S1 * g1["se"]) ** 2 + (S2 * g2["se"]) ** 2)}
        dec["B_minus_A_mixture"] = dm
        dec["chosen"] = "B_withE8" if dm["gain"] > ZB * dm["se"] else "A_noE8"
    else:
        dec["chosen"] = "A_noE8" if dec["A"]["met"] else ("B_withE8" if dec["B"]["met"] else None)
    res["decision"] = dec
    log("decision " + json.dumps(dec, default=str))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "rr_sub006"] + [f"rr_{a}" for a in arms])
        for n in EVAL:
            for m in sorted(F0[n]):
                w.writerow([n, m, RR[(n, "sub006")][m]] + [RR[(n, a)][m] for a in arms])
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cv", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    log(f"exp26 config sha256 {hashlib.sha256(open(os.path.join(HERE, 'config.json'), 'rb').read()).hexdigest()}")
    if args.stage == "cv":
        stage_cv(log)
    else:
        if not os.path.exists(os.path.join(HERE, "cv.json")):
            raise SystemExit("run --stage cv first")
        stage_eval(log, args.workers)


if __name__ == "__main__":
    main()

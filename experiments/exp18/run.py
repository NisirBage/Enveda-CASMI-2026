"""exp18: learned pairwise reranker vs sub005. See config.json (pre-registered, sha256 3d17b635...).

Run from the project root:  python experiments/exp18/run.py [--workers 4]
Caches (git-ignored) in data/processed/exp18/. Writes experiments/exp18/{sets.json, cv.json, model.json, results.json, per_molecule.csv, run.log}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "exp05"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
CACHE = "data/processed/exp18"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM, B5 = 1.5, 0.5
L2S = [0.01, 0.1, 1.0, 10.0, 100.0]
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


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


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pipeline2 import MAX_GUESSES, _POP, _fp_matrix, _h, Config, score_candidates
    from casmi.rerank_features import FEATURES, PairwiseLogistic, candidate_features
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}

    # ---- pools ----------------------------------------------------------------------------------------------
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    s16b = json.load(open("experiments/exp16b/sets.json"))
    prev = {"T": t16["answers"], "G1": s16b["G1"]["answers"], "E1": s16b["E1"]["answers"], "E2": s16b["E2"]["answers"]}
    prev_all = set().union(*map(set, prev.values()))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    coco = set(pq.read_table(f"{ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct",
                                                                     "precursor_error_ppm"]).to_pydict()
    rows_lib, row_key = {}, {}
    for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
        row_key[r] = k
        if (not t) and a in TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
            rows_lib.setdefault(k, {}).setdefault(l, []).append(r)
    del sm
    base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 1.0 and 157 <= mass.get(k, 0) <= 1159)
    in_coco = lambda k: bool(iks.get(k, set()) & coco)

    # ---- proximity ---------------------------------------------------------------------------------------------
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    ppath = os.path.join(CACHE, "proximity.pkl")
    prox = pickle.load(open("data/processed/exp16b/proximity.pkl", "rb"))
    if os.path.exists(ppath):
        prox.update(pickle.load(open(ppath, "rb")))

    def relatives(k, t):
        if k not in prox:
            best = np.zeros(len(s_key))
            for i in rows_of.get(k, []):
                a = fp[i]
                inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
                best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
            pk = np.zeros(len(keys_u))
            np.maximum.at(pk, code, best)
            pk[np.searchsorted(keys_u, k)] = -1.0
            sel = np.flatnonzero(pk >= 0.45)
            prox[k] = (list(zip(keys_u[sel].tolist(), pk[sel].tolist())), float(np.max(pk)))
        return {kk for kk, v in prox[k][0] if v >= t}

    def block(keys):
        out = set(keys)
        for k in sorted(keys):
            out |= relatives(k, 0.5)
        return out
    B0 = block(prev_all)
    log(f"blocked by T/G1/E1/E2 families: {len(B0):,} keys")

    def class1_set(cands, salt, n):
        sel = sorted(sorted(cands, key=lambda k: h(f"{SEED}:{salt}:{k}"))[:n])
        rows = {}
        for k in sel:
            lib = sorted(rows_lib[k], key=lambda l: h(f"{SEED}:exp16b_lib:{k}:{l}"))[0]
            for r in sorted(rows_lib[k][lib], key=lambda r: h(f"{SEED}:exp16b_rows:{r}"))[:16]:
                rows[r] = k
        return {"answers": sel, "rows": rows}

    def class2_set(cands, salt, n):
        sel = sorted(sorted(cands, key=lambda k: h(f"{SEED}:{salt}:{k}"))[:n])
        rows = {r: k for k in sel for r in sorted([r for l in rows_lib[k].values() for r in l],
                                                  key=lambda r: h(f"{SEED}:{salt}_rows:{r}"))[:16]}
        return {"answers": sel, "rows": rows}

    E3 = class2_set([k for k in base if in_coco(k) and k not in B0], "exp18_e3", 300)
    E4 = class1_set([k for k in base if len(rows_lib[k]) >= 2 and k not in B0 and k not in E3["answers"]], "exp18_e4", 300)
    B1 = block(set(E3["answers"]) | set(E4["answers"]))
    pool2 = [k for k in base if in_coco(k) and k not in B1]
    TR2a = class2_set(pool2, "exp18_tr2a", 600)
    TR2b = class2_set([k for k in pool2 if k not in TR2a["answers"]], "exp18_tr2b", 600)
    TR1 = class1_set([k for k in base if len(rows_lib[k]) >= 2 and k not in B1 and k not in TR2a["answers"] and k not in TR2b["answers"]],
                     "exp18_tr1", 600)
    pickle.dump({k: v for k, v in prox.items()}, open(ppath, "wb"))
    news = {"E3": E3, "E4": E4, "TR2a": TR2a, "TR2b": TR2b, "TR1": TR1}
    json.dump({n: {"answers": S["answers"], "query_rows": sorted(S["rows"])} for n, S in news.items()}, open(os.path.join(HERE, "sets.json"), "w"))
    res["sets"] = {n: {"molecules": len(S["answers"]), "queries": len(S["rows"])} for n, S in news.items()}
    res["disjointness"] = {"E3_E4_vs_prev_families": not ((set(E3["answers"]) | set(E4["answers"])) & B0),
                           "training_vs_E3_E4_families": not ((set(TR2a["answers"]) | set(TR2b["answers"]) | set(TR1["answers"])) & B1),
                           "blocked_keys_B0": len(B0), "blocked_keys_B1": len(B1)}
    log(f"sets {json.dumps(res['sets'])} disjoint {json.dumps(res['disjointness'])}")

    # ---- masked scoring ---------------------------------------------------------------------------------------
    def scored(name, rows, mask_fn, sha):
        p = os.path.join(CACHE, f"scored_{name}.pkl")
        side = p + ".mask_sha256"
        if os.path.exists(p) and (not os.path.exists(side) or open(side).read().strip() != sha):
            os.replace(p, p + ".superseded")
        if not os.path.exists(p):
            test = query_table(np.array(sorted(rows), dtype=np.int64), rows)
            sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask_fn, log=lambda s: print(f"    {name} {s}", flush=True))
            pickle.dump(sc, open(p, "wb"))
            open(side, "w").write(sha)
        return pickle.load(open(p, "rb"))

    def key_mask(keys):
        exa = pa.array(sorted(keys), pa.string())
        return (lambda row_id, ks, exa=exa: ~pc.is_in(ks, value_set=exa).to_numpy(zero_copy_only=False)), \
            hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()

    def row_mask(rows):
        exr = pa.array(sorted(rows), pa.int64())
        return (lambda row_id, ks, exr=exr: ~pc.is_in(pa.array(row_id), value_set=exr).to_numpy(zero_copy_only=False)), \
            hashlib.sha256(("rows:" + ",".join(map(str, sorted(rows)))).encode()).hexdigest()
    S, leak = {}, {}
    for name, sset, t in (("TR2a_P050", TR2a, 0.5), ("TR2b_P070", TR2b, 0.7), ("E3_P050", E3, 0.5), ("E3_P070", E3, 0.7)):
        ex = set(sset["answers"])
        for k in sset["answers"]:
            ex |= relatives(k, t)
        m, sha = key_mask(ex)
        sc = scored(name, sset["rows"], m, sha)
        S[name] = (sc, sset["rows"], "c2")
        leak[name] = {"excluded_keys": len(ex), "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                      "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)}
    pickle.dump({k: v for k, v in prox.items()}, open(ppath, "wb"))
    for name, sset in (("TR1", TR1), ("E4", E4)):
        m, sha = row_mask(sset["rows"])
        S[name] = (scored(name, sset["rows"], m, sha), sset["rows"], "c1")
    del fp
    S["T_P050"] = (pickle.load(open("data/processed/exp16/scored_T_P050.pkl", "rb")), {r: row_key[r] for r in t16["query_rows"]}, "c2")
    for n in ("E2_P050", "E2_P070"):
        S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b["E2"]["query_rows"]}, "c2")
    for n in ("G1", "E1"):
        S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b[n]["query_rows"]}, "c1")
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (pickle.load(open(p, "rb")), dict(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist())), "c1")
    res["leakage"] = leak
    log("scored " + json.dumps({n: len(v[0]) for n, v in S.items()}) + " leakage " + json.dumps(leak))

    # ---- features -------------------------------------------------------------------------------------------
    A = FragmentAsset("data/processed/fragments_v1")
    fpath = os.path.join(CACHE, "features.pkl")
    feats = pickle.load(open(fpath, "rb")) if os.path.exists(fpath) else {}
    specs = {}
    for n, (sc, rows, _) in S.items():
        rs = sorted(rows)
        if n in feats and n not in ("E3_P050", "E3_P070", "E4", "np_class1", "e180_class1"):
            continue
        qt = query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs})
        specs[n] = query_spectra(qt, Config())
        if n not in feats:
            feats[n] = {mid: candidate_features(d, specs[n].get(mid, []), A.masses, LAM) for mid, d in sc.items()}
            pickle.dump(feats, open(fpath, "wb"))
            log(f"features {n}: {len(feats[n])} queries")

    def positive(n, mid):
        items, _ = feats[n][mid]
        for i, (_, _, kind, ident, _) in enumerate(items):
            if (kind == "train" and ident == mid) or (kind == "coconut" and ident in iks.get(mid, ())):
                return i
        return None

    def ranked_list(n, mid, scores):
        items, _ = feats[n][mid]
        d = S[n][0][mid]
        order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))
        out = [(items[i][2], items[i][3], items[i][4]) for i in order[:MAX_GUESSES]]
        have = {x[1] for x in out}
        for k, smi in d["pad"]:
            if len(out) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                out.append(("train", k, smi))
        return out

    sub005 = lambda X: X[:, FEATURES.index("base")] + B5 * X[:, FEATURES.index("f_sqrt")] if len(X) else np.zeros(0)

    # ---- cross-validated selection of the L2 strength -------------------------------------------------------------
    TRAIN_SETS = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "TR1", "G1", "E1"]
    tq = [(n, mid) for n in TRAIN_SETS for mid in sorted(feats[n])]
    fold = {(n, mid): h(f"{SEED}:exp18_fold:{mid}") % 5 for n, mid in tq}
    res["training_queries"] = {"total": len(tq), "with_positive": sum(positive(n, m) is not None for n, m in tq)}

    def keyrank(n, mid, scores):
        p = positive(n, mid)
        if p is None:
            return None
        items, _ = feats[n][mid]
        order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))
        return order.index(p) + 1
    cv = {}
    base_rr = {q: rr(keyrank(*q, sub005(feats[q[0]][q[1]][1]))) for q in tq}
    for l2 in L2S:
        rr_m = {}
        for f in range(5):
            trn = [(feats[n][m][1], positive(n, m)) for n, m in tq if fold[(n, m)] != f and positive(n, m) is not None and len(feats[n][m][1]) > 1]
            model = PairwiseLogistic(l2).fit(trn)
            for n, m in tq:
                if fold[(n, m)] == f:
                    X = feats[n][m][1]
                    rr_m[(n, m)] = rr(keyrank(n, m, model.score(X) if len(X) else np.zeros(0)))
        c2 = [q for q in tq if S[q[0]][2] == "c2"]
        c1 = [q for q in tq if S[q[0]][2] == "c1"]
        cv[str(l2)] = {"cv_c2_mrr": float(np.mean([rr_m[q] for q in c2])), "cv_c1_mrr": float(np.mean([rr_m[q] for q in c1])),
                       "sub005_c2_mrr": float(np.mean([base_rr[q] for q in c2])), "sub005_c1_mrr": float(np.mean([base_rr[q] for q in c1]))}
        log(f"CV l2={l2}: {json.dumps({k: round(v, 4) for k, v in cv[str(l2)].items()})}")
    json.dump(cv, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= cv[str(l2)]["sub005_c1_mrr"] - 0.01]
    res["cv"] = cv
    res["qualifying_l2"] = qual
    if not qual:
        res["decision"] = {"rule_met": False, "reason": "no L2 strength passes the class-1 CV guard (null result)"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
        log("null: no qualifying L2")
        return
    sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_mrr"], l2))
    res["selected_l2"] = sel
    model = PairwiseLogistic(sel).fit([(feats[n][m][1], positive(n, m)) for n, m in tq if positive(n, m) is not None and len(feats[n][m][1]) > 1])
    json.dump(model.to_dict(), open(os.path.join(HERE, "model.json"), "w"), indent=2)
    res["model"] = {"l2": sel, "weights": dict(zip(FEATURES, [round(x, 4) for x in model.w]))}
    log(f"selected l2={sel}; weights {json.dumps(res['model']['weights'])}")

    # ---- evaluation (official-key matching) ---------------------------------------------------------------------
    EVAL = ["E3_P050", "E3_P070", "E4", "np_class1", "e180_class1"]
    M = {}
    from casmi.fragrank import rerank_lin
    res["sub005_from_features_equals_rerank_lin"] = {}
    for n in EVAL:
        M[(n, "sub005")] = {mid: ranked_list(n, mid, sub005(X)) for mid, (_, X) in feats[n].items()}
        M[(n, "model")] = {mid: ranked_list(n, mid, model.score(X) if len(X) else np.zeros(0)) for mid, (_, X) in feats[n].items()}
        ref = rerank_lin(S[n][0], specs[n], A, LAM, B5)
        res["sub005_from_features_equals_rerank_lin"][n] = all(ref[m] == M[(n, "sub005")][m] for m in ref)
    log("sub005 baseline == deployed rerank_lin: " + json.dumps(res["sub005_from_features_equals_rerank_lin"]))
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = {}
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json",
              "data/processed/exp16/official_keys.json", "data/processed/exp16b/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    ans = {}
    for n in EVAL:
        for mid in feats[n]:
            ans[mid] = rep.get(mid)
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans, pool.map(_comp, list(ans.values()))))
        cand = sorted({smi for m in M.values() for lst in m.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for m in M.values() for mid, lst in m.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(okp, "w"))

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    table, rows_out = {}, []
    for n in EVAL:
        mids = sorted(feats[n])
        a = np.array([rr(rank(M[(n, "sub005")][m], m)) for m in mids])
        b = np.array([rr(rank(M[(n, "model")][m], m)) for m in mids])
        d = b - a
        table[n] = {"sub005": round(float(a.mean()), 4), "model": round(float(b.mean()), 4), "gain": round(float(d.mean()), 4),
                    "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                    "rank1_sub005": int(sum(rank(M[(n, "sub005")][m], m) == 1 for m in mids)),
                    "rank1_model": int(sum(rank(M[(n, "model")][m], m) == 1 for m in mids))}
        for m in mids:
            rows_out.append([n, m, rank(M[(n, "sub005")][m], m) or "", rank(M[(n, "model")][m], m) or ""])
        log(f"{n}: {json.dumps(table[n])}")
    res["results"] = table
    t_ = table
    dec = {"E3_P050_gain": t_["E3_P050"]["gain"], "E3_P050_se": t_["E3_P050"]["se"],
           "c1_E3_P050_gain_gt_2se": t_["E3_P050"]["gain"] > 2 * t_["E3_P050"]["se"],
           "E3_P070_gain": t_["E3_P070"]["gain"], "c2_E3_P070_gain_ge_0": t_["E3_P070"]["gain"] >= 0,
           "losses": {n: -t_[n]["gain"] for n in ("E4", "np_class1", "e180_class1")}}
    dec["c3_class1_losses_le_0.01"] = all(v <= 0.01 for v in dec["losses"].values())
    dec["rule_met"] = bool(dec["c1_E3_P050_gain_gt_2se"] and dec["c2_E3_P070_gain_ge_0"] and dec["c3_class1_losses_le_0.01"])
    res["decision"] = dec
    log(f"decision {json.dumps(dec)}")
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "rank_sub005", "rank_model"])
        w.writerows(rows_out)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()

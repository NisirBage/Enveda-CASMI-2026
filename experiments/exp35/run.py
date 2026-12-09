"""exp35: PubChem channel with the documentation prior. See config.json.

  .venv/Scripts/python experiments/exp35/run.py --stage pcpop     -> data/processed/exp35/pc_pop.npy (aligned to exp20 pubchem_np1 rows)
  .venv/Scripts/python experiments/exp35/run.py --stage e11       -> data/processed/exp35/{pubchem,features20}_E11_P050.pkl (exp20-style)
  .venv/Scripts/python experiments/exp35/run.py --stage features  -> data/processed/exp35/features_{set}.pkl (V3c + C1c; 17 all / 16 pool)
  .venv/Scripts/python experiments/exp35/run.py --stage eval      -> results.json, per_molecule.csv, models (once)
Reuses exp20's scored, PubChem and feature caches, exp25/exp32 helpers and exp33's pool popularity read-only.
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e25 = _load("e25", os.path.join(ROOT, "experiments", "exp25", "run.py"))
e29 = _load("e29", os.path.join(ROOT, "experiments", "exp29", "run.py"))
e32 = _load("e32", os.path.join(ROOT, "experiments", "exp32", "run.py"))
e33 = _load("e33", os.path.join(ROOT, "experiments", "exp33", "run.py"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
W = 0.15
L2 = 1000.0
ZB = 3.0
CACHE = "data/processed/exp35"
C20 = "data/processed/exp20"
PC_NP1 = f"{C20}/pubchem_np1.parquet"
POPD = "data/external/pubchem_popularity"
V3C = f"{CACHE}/V3c/fp_model.npz"
C1C = f"{CACHE}/C1c/ce_model.npz"
TRAIN_B = ["TR1", "G1", "E1", "E4", "TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070"]
TRAIN_X = TRAIN_B + ["TRPa_P050", "TRPb_P070"]
C1_EVAL = ["E7", "np_class1", "e180_class1"]
EVAL = ["E5_P050", "E5_P070", "E6_P050", "E6_P070", "E11_P050"] + C1_EVAL
ALL = TRAIN_X + EVAL
sha = e29.sha
rr = e25.rr
zs = e32.zs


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


def _frag_e5(smi):
    """exp20's _frag_e5, defined here so that worker processes can import it."""
    from casmi.fragments import fragment_masses
    m = np.asarray(fragment_masses(smi), dtype=np.float64)
    e5 = np.round(m * 1e5).astype(np.int64)
    if not np.array_equal(e5 / 1e5, m) or (e5.size and (e5.max() >= 2**31 or e5.min() < 0)):
        raise ValueError(f"fragment mass encoding not exact for {smi}")
    return e5.astype(np.int32)


def check_models():
    tv = json.load(open(os.path.join(os.path.dirname(V3C), "training.json")))
    tc = json.load(open(os.path.join(os.path.dirname(C1C), "training.json")))
    v, c = sha(V3C), sha(C1C)
    if tv["fp_model_sha256"] != v:
        raise SystemExit("V3c weights differ from training.json")
    if tc["ce_model_sha256"] != c or tc["numpy_torch_max_abs_diff"] >= 1e-4 or tc["config"]["init_spec_sha256"] != v:
        raise SystemExit("C1c weights differ, failed the numpy check, or were not initialised from V3c")
    return v, c


# ---- stage: PubChem popularity aligned to pubchem_np1 rows ------------------------------------------------------------
def stage_pcpop(log):
    fast = pq.read_table(PC_NP1, columns=["fast_ik14"])["fast_ik14"].to_numpy(zero_copy_only=False).astype("S14")
    summ = {"pubchem_np1_rows": int(len(fast)), "pubchem_np1_sha256": sha(PC_NP1)}
    ukeys, inv = np.unique(fast, return_inverse=True)  # sorted distinct NP>=1 keys
    best = np.full(len(ukeys), -1.0)
    for pre in ("pc", "delta_pc", "growth_pc"):
        ik = np.load(f"{POPD}/{pre}_ik14.npy", mmap_mode="r")
        ls = np.load(f"{POPD}/{pre}_lsid.npy", mmap_mode="r")
        lp = np.load(f"{POPD}/{pre}_lpmid.npy", mmap_mode="r")
        log(f"{pre}: {len(ik):,} rows, dtype {ik.dtype}, {ls.dtype}")
        nmatch = 0
        for a0 in range(0, len(ik), 4_000_000):
            k = np.asarray(ik[a0:a0 + 4_000_000]).astype("S14")
            j = np.searchsorted(ukeys, k)
            j[j >= len(ukeys)] = 0
            hit = ukeys[j] == k
            if hit.any():
                v = np.asarray(ls[a0:a0 + 4_000_000], np.float64)[hit] + np.asarray(lp[a0:a0 + 4_000_000], np.float64)[hit]
                np.maximum.at(best, j[hit], v)
                nmatch += int(hit.sum())
        summ[f"{pre}_rows"] = int(len(ik))
        summ[f"{pre}_matched_rows"] = nmatch
    found = best[inv] >= 0
    out = np.where(found, best[inv], 0.0)
    summ.update({"matched_any": int(found.sum()), "match_share": float(found.mean()),
                 "pop_quantiles": {str(q): float(np.quantile(out[found], q)) for q in (0.1, 0.5, 0.9, 0.99)}})
    os.makedirs(CACHE, exist_ok=True)
    np.save(f"{CACHE}/pc_pop.npy", out)
    summ["pc_pop_sha256"] = sha(f"{CACHE}/pc_pop.npy")
    summ["source_files_sha256"] = {f: sha(f"{POPD}/{f}") for f in sorted(os.listdir(POPD)) if f.endswith(".npy")}
    json.dump(summ, open(os.path.join(HERE, "pcpop_summary.json"), "w"), indent=2)
    log("pcpop " + json.dumps({k: v for k, v in summ.items() if k != "source_files_sha256"}))


# ---- sets ---------------------------------------------------------------------------------------------------------------
def all_sets(log):
    S, _, _ = e25.scored_sets(log, compute=False)
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    s20 = json.load(open("experiments/exp20/sets.json"))
    for n, sname in (("E5_P050", "E5"), ("E5_P070", "E5"), ("TRPa_P050", "TRPa"), ("TRPb_P070", "TRPb")):
        S[n] = (pickle.load(open(f"{C20}/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s20[sname]["query_rows"]})
    S11, _, _ = e32.e11_sets(log, compute=False)
    S["E11_P050"] = S11["E11_P050"]
    S = {n: S[n] for n in ALL}
    return S


# ---- stage: E11 in exp20's form (pool + PubChem candidates, 12 features) ---------------------------------------------
def stage_e11(log, workers):
    from casmi.fragrank import query_spectra
    from casmi.pipeline2 import Config, load_external, score_external
    from casmi.rerank_features import combine_pc, pubchem_rows
    from run import query_table
    sc, rows = e32.e11_sets(log, compute=False)[0]["E11_P050"]
    p = f"{CACHE}/pubchem_E11_P050.pkl"
    if not os.path.exists(p):
        ext = load_external(PC_NP1)
        EXT = score_external(sc, **ext)
        del ext
        pickle.dump(EXT, open(p, "wb"))
    EXT = pickle.load(open(p, "rb"))
    log(f"E11_P050 PubChem candidates per query {np.mean([len(v) for v in EXT.values()]):.1f}")
    pcf = pickle.load(open(f"{C20}/pc_fragments.pkl", "rb"))
    fp_new = f"{CACHE}/pc_fragments_new.pkl"
    new = pickle.load(open(fp_new, "rb")) if os.path.exists(fp_new) else {}
    need = sorted({smi for lst in EXT.values() for _, smi, _, _, _ in lst} - set(pcf) - set(new))
    log(f"fragments: {len(need):,} new PubChem structures to fragment")
    if need:
        with Pool(workers) as pool:
            new.update(zip(need, pool.map(_frag_e5, need, chunksize=100)))
        pickle.dump(new, open(fp_new, "wb"))
    pcf.update(new)
    pc_masses = lambda smi: pcf[smi].astype(np.int64) / 1e5
    base = pickle.load(open("data/processed/exp32/base_E11_P050.pkl", "rb"))
    rs = sorted(rows)
    spec = query_spectra(query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs}), Config())
    out = {}
    for mid in sc:
        items_b, X11 = base[mid]
        items_p, R = pubchem_rows(EXT.get(mid, []), spec.get(mid, []), pc_masses, e25.LAM)
        items, X = combine_pc(items_b, X11, items_p, R)
        out[mid] = (items, X, len(items_b), X11)
    pickle.dump(out, open(f"{CACHE}/features20_E11_P050.pkl", "wb"))
    log(f"E11_P050 exp20-style features: {len(out)} queries")


def f20(n):
    return pickle.load(open(f"{CACHE}/features20_E11_P050.pkl" if n == "E11_P050" else f"{C20}/features_{n}.pkl", "rb"))


# ---- stage: V3c / C1c features -----------------------------------------------------------------------------------------
def stage_features(log):
    from casmi.cembed import CEModel, ce_features
    from casmi.fpmodel import FPModel, encode, fp_features
    from casmi.pipeline2 import _fp_matrix
    v_sha, c_sha = check_models()
    tag = f"{v_sha}:{c_sha}"
    S = all_sets(log)
    fe = e32.Feat()
    t = pq.read_table(PC_NP1, columns=["smiles", "fp"])
    pfp = dict(zip(t["smiles"].to_pylist(), _fp_matrix(t["fp"])))
    del t
    fpm, cem = FPModel.load(V3C), CEModel.load(C1C)

    def bits(items):
        out = np.zeros((len(items), 256), np.uint8)
        for i, (_, _, kind, _, smi) in enumerate(items):
            v = (fe.tfp if kind == "train" else fe.cfp if kind == "coconut" else pfp).get(smi)
            if v is not None:
                out[i] = v
        return np.unpackbits(out, axis=1)
    for n in ALL:
        p = f"{CACHE}/features_{n}.pkl"
        if os.path.exists(p) and open(p + ".tag").read().strip() == tag:
            continue
        F20 = f20(n)
        rows = S[n][1]
        byq = {}
        for r, k in rows.items():
            byq.setdefault(k, []).append(int(r))
        out = {}
        for mid, (items, X12, nb, X11) in F20.items():
            rs = [r for r in sorted(byq.get(mid, [])) if fe.off[r + 1] > fe.off[r]]
            enc = encode(fe.off, fe.smz, fe.sw, fe.spmz, fe.spos, fe.sac, np.array(rs, np.int64)) if rs else None
            pr = fpm.predict(enc).mean(axis=0) if rs else None
            q = cem.query(enc) if rs else None
            B = bits(items)

            def fpce(Bm, X):
                if not len(X):
                    return np.zeros((0, X.shape[1] + 5))
                Xf = fp_features(pr, Bm.astype(np.float64)) if pr is not None else np.zeros((len(X), 3))
                Xc = ce_features(cem, q, Bm.astype(np.float32))
                return np.column_stack([X, Xf, Xc])
            X16p = fpce(B[:nb], np.asarray(X11, float).reshape(nb, 11))
            X17 = np.column_stack([fpce(B, np.asarray(X12, float)[:, :11]), np.asarray(X12, float)[:, 11]]) if len(items) else np.zeros((0, 17))
            out[mid] = (items, X17, nb, X16p, q is None)
        pickle.dump(out, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        open(p + ".tag", "w").write(tag)
        log(f"features {n}: {len(out)} queries, mean candidates {np.mean([len(v[0]) for v in out.values()]):.1f}, "
            f"PubChem share {np.mean([1 - v[2] / max(len(v[0]), 1) for v in out.values()]):.3f}")
    log("features done")


def load_F(names):
    v_sha, c_sha = check_models()
    tag = f"{v_sha}:{c_sha}"
    F = {}
    for n in names:
        p = f"{CACHE}/features_{n}.pkl"
        if open(p + ".tag").read().strip() != tag:
            raise SystemExit(f"stale {p}")
        F[n] = pickle.load(open(p, "rb"))
    return F


# ---- stage: eval (once) ------------------------------------------------------------------------------------------------
def stage_eval(log, workers):
    from casmi.cembed import FEATURES_CE
    from casmi.pipeline2 import MAX_GUESSES
    from casmi.rerank_features import PairwiseLogistic
    if os.path.exists(os.path.join(HERE, "results.json")):
        raise SystemExit("results.json exists: the evaluation is run once")
    v_sha, c_sha = check_models()
    res = {"config_sha256": sha(os.path.join(HERE, "config.json")), "v3c_sha256": v_sha, "c1c_sha256": c_sha, "w": W, "l2": L2,
           "pc_pop_sha256": sha(f"{CACHE}/pc_pop.npy")}
    cx = e29.Ctx()
    S = all_sets(log)
    F = load_F(ALL)
    pop_pool = e33.Pop(cx)
    pcp = np.load(f"{CACHE}/pc_pop.npy")
    pfast = pq.read_table(PC_NP1, columns=["fast_ik14"])["fast_ik14"].to_pylist()
    pc_pop = {}
    for k, v in zip(pfast, pcp):
        if v > pc_pop.get(k, -1.0):
            pc_pop[k] = float(v)
    del pfast, pcp

    def popv(items):
        out = np.zeros(len(items))
        pool_idx = [i for i, it in enumerate(items) if it[2] != "pubchem"]
        if pool_idx:
            out[pool_idx] = pop_pool.of([items[i] for i in pool_idx])
        for i, it in enumerate(items):
            if it[2] == "pubchem":
                out[i] = pc_pop.get(it[3], 0.0)
        return out
    names17 = FEATURES_CE + ["is_pubchem"]

    def fit(sets, col, names, pool_only):
        trn = []
        for n in sets:
            for m in sorted(F[n]):
                items, X17, nb, X16p, _ = F[n][m]
                it, X = (items[:nb], X16p) if pool_only else (items, X17)
                p_ = cx.positive(it, m)
                if p_ is not None and len(X) > 1:
                    trn.append((X, p_))
        return PairwiseLogistic(L2, names).fit(trn), len(trn)
    mb, nb_ = fit(TRAIN_B, 3, FEATURES_CE, True)
    mx, nx_ = fit(TRAIN_X, 1, names17, False)
    json.dump(mb.to_dict(), open(os.path.join(HERE, "model_sub011c.json"), "w"), indent=2)
    json.dump(mx.to_dict(), open(os.path.join(HERE, "model_exp35.json"), "w"), indent=2)
    res["training_queries"] = {"sub011c": nb_, "exp35": nx_}
    res["weights"] = {"sub011c": dict(zip(FEATURES_CE, [round(float(x), 4) for x in mb.w])),
                      "exp35": dict(zip(names17, [round(float(x), 4) for x in mx.w]))}
    log("weights " + json.dumps(res["weights"]))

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
    variants = ["sub011c", "exp35", "exp35_noprior"]
    M = {(n, v): {} for n in EVAL for v in variants}
    pc_top1, match = {}, {}
    for n in EVAL:
        hit = tot = 0
        for mid, (items, X17, nb, X16p, _) in F[n].items():
            pb = popv(items[:nb])
            sb = zs(mb.score(X16p)) + W * pb if nb else np.zeros(0)
            M[(n, "sub011c")][mid] = ranked_list(n, mid, items[:nb], sb)
            sx = mx.score(X17) if len(items) else np.zeros(0)
            px = popv(items)
            M[(n, "exp35")][mid] = ranked_list(n, mid, items, zs(sx) + W * px)
            M[(n, "exp35_noprior")][mid] = ranked_list(n, mid, items, sx)
            hit += sum(1 for i, it in enumerate(items) if it[2] == "pubchem" and it[3] in pc_pop)
            tot += sum(1 for it in items if it[2] == "pubchem")
        match[n] = hit / max(tot, 1)
        pc_top1[n] = float(np.mean([bool(M[(n, "exp35")][m]) and M[(n, "exp35")][m][0][0] == "pubchem" for m in F[n]]))
        log(f"{n}: PubChem pop match {match[n]:.3f}; top-1 PubChem share {pc_top1[n]:.3f}")
    res["pubchem_pop_match"], res["top1_pubchem_share"] = match, pc_top1

    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = f"{CACHE}/official_keys.json"
    okeys = {}
    for p in ("data/processed/exp25/official_keys.json", f"{C20}/official_keys.json", "data/processed/exp33/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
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
    json.dump(okeys, open(okp, "w"))
    log(f"official keys computed for {len(need):,} new same-composition candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    RR = {k: {m: rr(rank(lst, m)) for m, lst in mm.items()} for k, mm in M.items()}

    def comp(n, a, b="sub011c"):
        qs = sorted(F[n])
        d = np.array([RR[(n, a)][m] - RR[(n, b)][m] for m in qs])
        se = e29.cluster_se(d, qs)
        return {"n": len(qs), b: float(np.mean([RR[(n, b)][m] for m in qs])), a: float(np.mean([RR[(n, a)][m] for m in qs])),
                "gain": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else None,
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    t = {v: {n: comp(n, v) for n in EVAL} for v in variants[1:]}
    for n in EVAL:
        log(f"exp35 {n}: " + json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t["exp35"][n].items()}))
    log("exp35_noprior (reported): " + json.dumps({n: round(t["exp35_noprior"][n]["gain"], 4) for n in EVAL}))
    res["results"] = t
    x = t["exp35"]
    dec = {"c1_E5_P050_gain_gt_3se": x["E5_P050"]["gain"] > ZB * x["E5_P050"]["se"],
           "c2_pool_losses_le_0.01": all(-x[n]["gain"] <= 0.01 for n in ("E6_P050", "E6_P070", "E11_P050")),
           "c3_class1_losses_le_0.01": all(-x[n]["gain"] <= 0.01 for n in C1_EVAL)}
    dec["rule_met"] = all(dec.values())
    res["decision"] = dec
    log("decision " + json.dumps(dec))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14"] + [f"rr_{v}" for v in variants])
        for n in EVAL:
            for m in sorted(F[n]):
                w.writerow([n, m] + [RR[(n, v)][m] for v in variants])
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pcpop", "e11", "features", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    log(f"exp35 config sha256 {sha(os.path.join(HERE, 'config.json'))}")
    if args.stage == "pcpop":
        stage_pcpop(log)
    elif args.stage == "e11":
        stage_e11(log, args.workers)
    elif args.stage == "features":
        stage_features(log)
    else:
        stage_eval(log, args.workers)


if __name__ == "__main__":
    main()

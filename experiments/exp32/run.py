"""exp32: fixed equal-weight fusion of sub009b and sub010b (exp31 V3b/C1b), judged once on E11. See config.json.

  .venv/Scripts/python experiments/exp32/run.py --stage score     -> data/processed/exp32/scored_E11_P0{50,70}.pkl (masked scoring)
  .venv/Scripts/python experiments/exp32/run.py --stage features  -> data/processed/exp32/features_{set}.pkl (16 features, V3b + C1b)
  .venv/Scripts/python experiments/exp32/run.py --stage cv        -> cv.json (training-set CV of sub009b / sub010b / fusion_b; reported only)
  .venv/Scripts/python experiments/exp32/run.py --stage eval      -> results.json, models, per_molecule.csv (once)
Reuses exp25's scoring, base-feature caches and helpers and exp29's helpers read-only.
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e25 = _load("e25", os.path.join(ROOT, "experiments", "exp25", "run.py"))  # src/ and exp05/ on sys.path
e29 = _load("e29", os.path.join(ROOT, "experiments", "exp29", "run.py"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
ZB = 2.0
L2 = 1000.0
TRAIN = e29.TRAIN
C1_TRAIN = e29.C1_TRAIN
C1_EVAL = ["E9", "np_class1", "e180_class1"]
E11 = ["E11_P050", "E11_P070"]
EVAL = E11 + ["E11_np05"] + C1_EVAL + ["E10_P050"]
ALL = TRAIN + E11 + C1_EVAL + ["E10_P050"]
CACHE = "data/processed/exp32"
V3B = "data/processed/exp31/V3b/fp_model.npz"
C1B = "data/processed/exp31/C1b/ce_model.npz"
V3B_SHA = "c507243e714423a0"  # prefix, checked against training.json below
SYSTEMS = ["sub009b", "sub010b", "fusion_b"]
sha = e29.sha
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


def zs(s):
    s = np.asarray(s, float)
    if len(s) == 0:
        return s
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def check_models():
    tv = json.load(open(os.path.join(os.path.dirname(V3B), "training.json")))
    tc = json.load(open(os.path.join(os.path.dirname(C1B), "training.json")))
    v, c = sha(V3B), sha(C1B)
    if not v.startswith(V3B_SHA) or tv.get("fp_model_sha256", v) != v:
        raise SystemExit("V3b weights differ from exp31")
    if tc["ce_model_sha256"] != c or tc["numpy_torch_max_abs_diff"] >= 1e-4 or tc["config"]["init_spec_sha256"] != v:
        raise SystemExit("C1b weights differ from exp31 or failed the numpy check")
    return v, c


# ---- E11 scored sets ------------------------------------------------------------------------------------------------
def e11_sets(log, compute):
    from casmi.pipeline2 import Config, score_candidates
    from run import query_table  # exp05 helper
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    s31 = json.load(open("experiments/exp31/sets.json"))["E11"]
    prox = pickle.load(open("data/processed/exp31/proximity_e11.pkl", "rb"))
    qrows = {r: row_key[r] for r in s31["query_rows"]}
    assert set(qrows.values()) <= set(s31["answers"]) and len(s31["answers"]) == 304
    S, leak = {}, {}
    os.makedirs(CACHE, exist_ok=True)
    for t, suf in ((0.5, "P050"), (0.7, "P070")):
        name = f"E11_{suf}"
        ex = set(s31["answers"])
        for k in s31["answers"]:
            ex |= {kk for kk, v in prox[k][0] if v >= t}
        exa = pa.array(sorted(ex), pa.string())
        msha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
        p = os.path.join(CACHE, f"scored_{name}.pkl")
        side = p + ".mask_sha256"
        if os.path.exists(p) and open(side).read().strip() != msha:
            raise RuntimeError(f"mask mismatch for {p}")
        if not os.path.exists(p):
            if not compute:
                raise RuntimeError(f"missing {p}; run --stage score")
            test = query_table(np.array(sorted(qrows), dtype=np.int64), qrows)
            sc = score_candidates(test, e25.TRAIN, e25.ASSETS, Config(),
                                  reference_row_mask=lambda row_id, ks, exa=exa: ~pc.is_in(ks, value_set=exa).to_numpy(zero_copy_only=False),
                                  log=lambda s: print(f"    {name} {s}", flush=True))
            pickle.dump(sc, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(side, "w").write(msha)
        sc = pickle.load(open(p, "rb"))
        S[name] = (sc, qrows)
        leak[name] = {"excluded_keys": len(ex), "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                      "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex),
                      "molecules": len(sc)}
        log(f"scored {name}: {json.dumps(leak[name])}")
        if leak[name]["excluded_in_neighbours"] or leak[name]["excluded_in_training_candidates"]:
            raise SystemExit(f"leakage in {name}")
    return S, leak, s31


def all_sets(log):
    S, _, _ = e25.scored_sets(log, compute=False)
    S = {n: S[n] for n in ALL if n in S}
    S11, leak, s31 = e11_sets(log, compute=False)
    S.update(S11)
    assert set(S) == set(ALL), set(ALL) - set(S)
    return S, leak, s31


def stage_score(log):
    e11_sets(log, compute=True)


# ---- features -------------------------------------------------------------------------------------------------------
def base_features(log, S):
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pipeline2 import Config
    from casmi.rerank_features import candidate_features
    from run import query_table
    B = {}
    A = None
    for n in ALL:
        p = os.path.join(e25.CACHE if not n.startswith("E11") else CACHE, f"base_{n}.pkl")
        if os.path.exists(p):
            B[n] = pickle.load(open(p, "rb"))
            continue
        assert n.startswith("E11"), f"missing exp25 base cache {p}"
        A = A or FragmentAsset("data/processed/fragments_v1")
        sc, rows = S[n]
        rs = sorted(rows)
        specs = query_spectra(query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs}), Config())
        base = {mid: candidate_features(d, specs.get(mid, []), A.masses, e25.LAM) for mid, d in sc.items()}
        pickle.dump(base, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        B[n] = base
        log(f"base features {n}: {len(base)} queries")
    return B


class Feat:
    def __init__(self):
        from casmi.pipeline2 import _fp_matrix
        St = {n: np.load(f"{e25.C22}/store_{n}.npy", mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode")}
        self.off, self.smz, self.sw = np.asarray(St["off"]), St["mz"], St["w"]
        self.spmz, self.spos, self.sac = np.asarray(St["pmz"]), np.asarray(St["pos"]), np.asarray(St["acode"]).astype(np.int64)
        smap = pq.read_table(f"{e25.ASSETS}/structure_map.parquet", columns=["normalized_smiles", "fp"])
        self.tfp = dict(zip(smap["normalized_smiles"].to_pylist(), _fp_matrix(smap["fp"])))
        coc = pq.read_table(f"{e25.ASSETS}/coconut.parquet", columns=["smiles", "fp"])
        self.cfp = dict(zip(coc["smiles"].to_pylist(), _fp_matrix(coc["fp"])))

    def cand_bits(self, items):
        out = np.zeros((len(items), 256), np.uint8)
        for i, (_, _, kind, _, smi) in enumerate(items):
            v = (self.tfp if kind == "train" else self.cfp).get(smi)
            if v is not None:
                out[i] = v
        return np.unpackbits(out, axis=1)

    def compute(self, fpm, cem, base, rows):
        """{mid: (items, X16, X14, nospec)} exactly as exp25 (X14) and exp29 (X16)."""
        from casmi.cembed import ce_features
        from casmi.fpmodel import encode, fp_features
        byq = {}
        for r, k in rows.items():
            byq.setdefault(k, []).append(int(r))
        out = {}
        for mid, (items, X11) in base.items():
            rs = [r for r in sorted(byq.get(mid, [])) if self.off[r + 1] > self.off[r]]
            enc = encode(self.off, self.smz, self.sw, self.spmz, self.spos, self.sac, np.array(rs, np.int64)) if rs else None
            bits = self.cand_bits(items)
            pr = fpm.predict(enc).mean(axis=0) if rs else None
            Xf = fp_features(pr, bits.astype(np.float64)) if (pr is not None and len(items)) else np.zeros((len(items), 3))
            X14 = np.column_stack([X11, Xf]) if len(items) else np.zeros((0, 14))
            q = cem.query(enc) if rs else None
            Xc = ce_features(cem, q, bits.astype(np.float32)) if len(items) else np.zeros((0, 2))
            out[mid] = (items, np.column_stack([X14, Xc]) if len(items) else np.zeros((0, 16)), X14, q is None)
        return out


def stage_features(log):
    from casmi.cembed import CEModel
    from casmi.fpmodel import FPModel
    v_sha, c_sha = check_models()
    tag = f"{v_sha}:{c_sha}"
    S, _, _ = all_sets(log)
    B = base_features(log, S)
    fe = Feat()
    # regression check: the original V3 + C1 through this code must reproduce exp29's cached features on E9
    ref = pickle.load(open(f"{e29.CACHE}/features_E9.pkl", "rb"))
    got = fe.compute(FPModel.load(f"{e29.V3}/fp_model.npz"), CEModel.load(e29.CE), B["E9"], S["E9"][1])
    dmax = max((float(np.abs(got[m][1] - ref[m][1]).max()) for m in ref if len(ref[m][1])), default=0.0)
    same = set(got) == set(ref) and all(got[m][0] == ref[m][0] and got[m][3] == ref[m][3] for m in ref)
    log(f"regression check vs exp29 E9 features: identical items {same}, max abs feature diff {dmax:.3g}")
    if not same or dmax > 1e-6:
        raise SystemExit("feature code does not reproduce exp29")
    json.dump({"E9_items_identical": same, "E9_max_abs_diff": dmax}, open(os.path.join(HERE, "feature_check.json"), "w"), indent=2)
    fpm, cem = FPModel.load(V3B), CEModel.load(C1B)
    for n in ALL:
        p = os.path.join(CACHE, f"features_{n}.pkl")
        if os.path.exists(p) and open(p + ".tag").read().strip() == tag:
            continue
        out = fe.compute(fpm, cem, B[n], S[n][1])
        pickle.dump(out, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        open(p + ".tag", "w").write(tag)
        log(f"features {n}: {len(out)} queries, {sum(v[3] for v in out.values())} without spectra")
    log("features done")


def load_F(names):
    v_sha, c_sha = check_models()
    tag = f"{v_sha}:{c_sha}"
    F = {}
    for n in names:
        p = os.path.join(CACHE, f"features_{n}.pkl")
        if open(p + ".tag").read().strip() != tag:
            raise SystemExit(f"stale {p}")
        F[n] = pickle.load(open(p, "rb"))
    return F


def scorers(m9, m10):
    def s(system, X, X14):
        if not len(X):
            return np.zeros(0)
        if system == "sub009b":
            return m9.score(X14)
        if system == "sub010b":
            return m10.score(X)
        return 0.5 * zs(m9.score(X14)) + 0.5 * zs(m10.score(X))
    return s


# ---- CV (reported only) ---------------------------------------------------------------------------------------------
def stage_cv(log):
    from casmi.cembed import FEATURES_CE
    from casmi.fpmodel import FEATURES_FP
    from casmi.rerank_features import PairwiseLogistic
    cx = e29.Ctx()
    F = load_F(TRAIN)
    tq = [(n, m) for n in TRAIN for m in sorted(F[n])]
    fold = {q: e25.h(f"{e29.SEED}:exp29_fold:{q[1]}") % 5 for q in tq}
    pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    rrm = {s: {} for s in SYSTEMS}
    for f in range(5):
        trn = [(n, m) for n, m in tq if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1]
        m9 = PairwiseLogistic(L2, FEATURES_FP).fit([(F[n][m][2], pos[(n, m)]) for n, m in trn])
        m10 = PairwiseLogistic(L2, FEATURES_CE).fit([(F[n][m][1], pos[(n, m)]) for n, m in trn])
        sc = scorers(m9, m10)
        for q in tq:
            if fold[q] == f:
                it, X, X14, _ = F[q[0]][q[1]]
                for s in SYSTEMS:
                    rrm[s][q] = rr(cx.keyrank(it, q[1], sc(s, X, X14), pos[q]))
        log(f"fold {f} done")
    out = {"config_sha256": sha(os.path.join(HERE, "config.json")), "l2": L2, "folds": "exp29 (sha1(seed:exp29_fold:key) mod 5)"}
    for s in SYSTEMS:
        out[s] = {c: float(np.mean([rrm[s][q] for q in tq if (q[0] in C1_TRAIN) == (c == "c1")])) for c in ("c1", "c2")}
        log(f"CV {s}: " + json.dumps({k: round(v, 4) for k, v in out[s].items()}))
    json.dump(out, open(os.path.join(HERE, "cv.json"), "w"), indent=2)


# ---- eval (once) ----------------------------------------------------------------------------------------------------
def stage_eval(log, workers):
    from casmi.cembed import FEATURES_CE
    from casmi.fpmodel import FEATURES_FP
    from casmi.pipeline2 import MAX_GUESSES
    from casmi.rerank_features import PairwiseLogistic
    if os.path.exists(os.path.join(HERE, "results.json")):
        raise SystemExit("results.json exists: the evaluation is run once")
    v_sha, c_sha = check_models()
    res = {"config_sha256": sha(os.path.join(HERE, "config.json")), "v3b_sha256": v_sha, "c1b_sha256": c_sha, "l2": L2}
    cx = e29.Ctx()
    S, leak, s31 = all_sets(log)
    res["leakage"] = leak
    F = load_F(ALL)
    np05 = set(s31["np05_answers"])
    F["E11_np05"] = {m: x for m, x in F["E11_P050"].items() if m in np05}
    S["E11_np05"] = S["E11_P050"]
    tq = [(n, m) for n in TRAIN for m in sorted(F[n])]
    pos = {q: cx.positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    trn = [(n, m) for n, m in tq if pos[(n, m)] is not None and len(F[n][m][1]) > 1]
    m9 = PairwiseLogistic(L2, FEATURES_FP).fit([(F[n][m][2], pos[(n, m)]) for n, m in trn])
    m10 = PairwiseLogistic(L2, FEATURES_CE).fit([(F[n][m][1], pos[(n, m)]) for n, m in trn])
    json.dump(m9.to_dict(), open(os.path.join(HERE, "model_sub009b.json"), "w"), indent=2)
    json.dump(m10.to_dict(), open(os.path.join(HERE, "model_sub010b.json"), "w"), indent=2)
    res["weights"] = {"sub009b": dict(zip(FEATURES_FP, [round(float(x), 4) for x in m9.w])),
                      "sub010b": dict(zip(FEATURES_CE, [round(float(x), 4) for x in m10.w]))}
    log("weights " + json.dumps(res["weights"]))
    sc = scorers(m9, m10)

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
    M = {(n, s): {mid: ranked_list(n, mid, it, sc(s, X, X14)) for mid, (it, X, X14, _) in F[n].items()} for n in EVAL for s in SYSTEMS}
    top1_diff = {n: float(np.mean([M[(n, "fusion_b")][m][:1] != M[(n, "sub010b")][m][:1] for m in F[n]])) for n in EVAL}

    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = json.load(open(okp if os.path.exists(okp) else "data/processed/exp25/official_keys.json"))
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

    def comp(names, a, b):
        qs = [(n, m) for n in names for m in sorted(F[n])]
        d = np.array([RR[(n, a)][m] - RR[(n, b)][m] for n, m in qs])
        se = e29.cluster_se(d, [m for _, m in qs])
        return {"n": len(qs), b: float(np.mean([RR[(n, b)][m] for n, m in qs])), a: float(np.mean([RR[(n, a)][m] for n, m in qs])),
                "gain": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else None,
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    t = {}
    for a, b in (("fusion_b", "sub010b"), ("sub010b", "sub009b"), ("fusion_b", "sub009b")):
        key = f"{a}_vs_{b}"
        t[key] = {n: comp([n], a, b) for n in EVAL}
        t[key]["class1_pooled"] = comp(C1_EVAL, a, b)
        for n in EVAL + ["class1_pooled"]:
            log(f"{key} {n}: " + json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t[key][n].items()}))
    res["results"] = t
    res["top1_differs_fusion_vs_sub010b"] = top1_diff
    f = t["fusion_b_vs_sub010b"]
    dec = {"c1_E11_P050_gain_gt_2se": f["E11_P050"]["gain"] > ZB * f["E11_P050"]["se"],
           "c2_E11_P070_loss_le_0.01": -f["E11_P070"]["gain"] <= 0.01,
           "c3_class1_each_loss_le_0.01": all(-f[n]["gain"] <= 0.01 for n in C1_EVAL)}
    dec["rule_met"] = all(dec.values())
    res["decision"] = dec
    r = t["sub010b_vs_sub009b"]["E11_P050"]
    res["replication_read"] = {"E11_P050_gain": r["gain"], "se": r["se"], "z": r["z"], "E10_P050_prediction": 0.031,
                               "replicated_direction": r["gain"] > 0}
    log("decision " + json.dumps(dec))
    log("replication " + json.dumps(res["replication_read"]))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14"] + [f"rr_{s}" for s in SYSTEMS])
        for n in EVAL:
            for m in sorted(F[n]):
                w.writerow([n, m] + [RR[(n, s)][m] for s in SYSTEMS])
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["score", "features", "cv", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    log(f"exp32 config sha256 {sha(os.path.join(HERE, 'config.json'))}")
    {"score": stage_score, "features": stage_features, "cv": stage_cv}.get(args.stage, lambda l: stage_eval(l, args.workers))(log)


if __name__ == "__main__":
    main()

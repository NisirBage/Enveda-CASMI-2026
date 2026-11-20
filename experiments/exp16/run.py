"""exp16: fragmentation-score reranking of database candidates. See config.json (pre-registered, sha256 aaf5992f...).

Run from the project root:  python experiments/exp16/run.py [--workers 4]
Caches (git-ignored) in data/processed/exp16/. Writes experiments/exp16/{tuning_set.json, results.json, per_molecule.csv, run.log}.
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
CACHE = "data/processed/exp16"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM = 1.5
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
RULES = ["R0"] + [f"RANK_{a}" for a in (0.25, 0.5, 0.75)] + [f"LIN_{b}" for b in (0.5, 1.0, 2.0)]


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


def _frag(smi):
    from casmi.fragments import fragment_masses
    return smi, fragment_masses(smi)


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
    from casmi.fragments import explanation_score
    from casmi.pipeline2 import MAX_GUESSES, _POP, _fp_matrix, _h, Config, merge, score_candidates
    from casmi.spectra import clean_spectrum
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}

    # ---- 1. tuning set T ---------------------------------------------------------------------------------------
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    coco = set(pq.read_table(f"{ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct",
                                                                     "precursor_error_ppm"]).to_pydict()
    rows_t = {}
    for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
        if (not t) and a in TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
            rows_t.setdefault(k, []).append(r)
    del sm
    elig = sorted(k for k in rows_t if k not in used and nps.get(k, -9) >= 1.0 and 157 <= mass.get(k, 0) <= 1159 and iks.get(k, set()) & coco)
    selT = sorted(sorted(elig, key=lambda k: h(f"{SEED}:exp16_tune:{k}"))[:300])
    T = {"answers": {k: rep[k] for k in selT},
         "rows": {r: k for k in selT for r in sorted(rows_t[k], key=lambda r: h(f"{SEED}:exp16_tune_rows:{r}"))[:16]}}
    del rows_t, coco
    json.dump({"answers": selT, "query_rows": sorted(T["rows"]), "eligible_pool": len(elig)}, open(os.path.join(HERE, "tuning_set.json"), "w"))
    res["tuning_set"] = {"molecules": len(selT), "query_spectra": len(T["rows"]), "eligible_pool": len(elig)}
    log(f"tuning set: {res['tuning_set']}")

    # ---- 2. P050 mask for T (exp15's rule) and scoring ------------------------------------------------------------
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    ex = set(selT)
    near = []
    for k in selT:
        best = np.zeros(len(s_key))
        for i in rows_of.get(k, []):
            a = fp[i]
            inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
        per_key = np.zeros(len(keys_u))
        np.maximum.at(per_key, code, best)
        per_key[np.searchsorted(keys_u, k)] = -1.0
        ex |= set(keys_u[per_key >= 0.5].tolist())
        near.append(per_key.astype(np.float32))
    keep_mask = ~np.isin(keys_u, np.array(sorted(ex), dtype=object))
    near_after = [float(pk[keep_mask].max()) for pk in near]
    del fp, near
    ex_sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
    res["tuning_mask"] = {"excluded_keys": len(ex), "exclusion_sha256": ex_sha, "nearest_relative_max": max(near_after)}
    log(f"tuning mask: {res['tuning_mask']}")
    tpath = os.path.join(CACHE, "scored_T_P050.pkl")
    if os.path.exists(tpath) and open(tpath + ".excl_sha256").read().strip() != ex_sha:
        os.replace(tpath, tpath + ".superseded")
    if not os.path.exists(tpath):
        exa = pa.array(sorted(ex), pa.string())
        mask = lambda row_id, keys: ~pc.is_in(keys, value_set=exa).to_numpy(zero_copy_only=False)
        test = query_table(np.array(sorted(T["rows"]), dtype=np.int64), T["rows"])
        sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask, log=lambda s: print(f"    T {s}", flush=True))
        pickle.dump(sc, open(tpath, "wb"))
        open(tpath + ".excl_sha256", "w").write(ex_sha)
    scT = pickle.load(open(tpath, "rb"))
    res["tuning_mask"]["leak_neighbours"] = sum(1 for d in scT.values() for k, _ in d["nb_struct"] if k in ex)
    res["tuning_mask"]["leak_training_candidates"] = sum(1 for d in scT.values() for c in d["train"] if c[0] in ex)

    # ---- 3. evaluation sets (frozen) ------------------------------------------------------------------------------
    sets = {"T_P050": (scT, T["answers"], T["rows"])}
    rowsA = {r: k for r, k in zip(load_query_set("np_class1", "v5").queries["row_id"].to_pylist(),
                                  load_query_set("np_class1", "v5").queries["scoring_ik14"].to_pylist())}
    ansA = load_query_set("np_class1", "v5").answers
    for v in ("P050", "P070", "P100"):
        sets[f"A_{v}"] = (pickle.load(open(f"data/processed/exp15/scored_A_np_{v}.pkl", "rb")), ansA, rowsA)
    qB = json.load(open("experiments/exp15/populations.json"))["B_e180"]
    sc_b = pickle.load(open("data/processed/exp15/scored_B_e180_P050.pkl", "rb"))
    sm2 = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    rk = dict(zip(sm2["row_id"], sm2["scoring_ik14"]))
    del sm2
    rowsB = {r: rk[r] for r in qB["query_rows"]}
    sets["B_P050"] = (sc_b, {k: rep[k] for k in qB["answers"]}, rowsB)
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        sets[g] = (pickle.load(open(p, "rb")), q.answers, dict(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist())))
    log("sets: " + json.dumps({n: len(v[0]) for n, v in sets.items()}))

    # ---- 4. query spectra (cleaned as pipeline2) and candidate fragments ---------------------------------------
    allrows = {}
    for n, (_, _, rows) in sets.items():
        allrows.update(rows)
    qt = query_table(np.array(sorted(allrows), dtype=np.int64), allrows)
    spec = {}
    cfg = Config()
    for rid, mid, mzs, its, pmz, md in zip(qt["row_id"].to_pylist(), qt["molecule_id"].to_pylist(), qt["ms2_mzs"].to_pylist(),
                                            qt["ms2_normalized_intensities"].to_pylist(), qt["precursor_mz"].to_pylist(),
                                            qt["ionization_mode"].to_pylist()):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity, max_peaks=cfg.max_peaks,
                                precursor_margin=cfg.precursor_margin)
        spec[rid] = (np.asarray(mz, float), np.asarray(it, float), md)
    del qt
    fpath = os.path.join(CACHE, "fragments.pkl")
    frags = pickle.load(open(fpath, "rb")) if os.path.exists(fpath) else {}
    need = sorted({c[1] for sc, _, _ in sets.values() for d in sc.values() for c in d["train"] + d["coconut"]} - set(frags))
    log(f"fragmenting {len(need):,} candidate structures")
    with Pool(args.workers) as pool:
        for i in range(0, len(need), 20000):
            frags.update(pool.map(_frag, need[i:i + 20000], chunksize=64))
    pickle.dump(frags, open(fpath, "wb"))
    res["fragments"] = {"structures": len(frags), "empty": sum(1 for v in frags.values() if v.size == 0),
                        "median_fragments": float(np.median([v.size for v in frags.values()]))}
    log(f"fragments: {res['fragments']}")

    # ---- 5. rules ----------------------------------------------------------------------------------------------
    fcache = {}

    def frag_score(set_name, mid, smi, mol_rows):
        key = (set_name, mid, smi)
        if key not in fcache:
            qs = [spec[r] for r in mol_rows.get(mid, []) if r in spec]
            fcache[key] = float(np.mean([explanation_score(mz, it, frags[smi], md) for mz, it, md in qs])) if qs else 0.0
        return fcache[key]

    def rank_rule(set_name, sc, rows, rule):
        mol_rows = {}
        for r, k in rows.items():
            mol_rows.setdefault(k, []).append(r)
        out = {}
        for mid, d in sc.items():
            items = [(s1, ppm, _h(k, SEED), "train", k, smi) for k, smi, s1, ppm in d["train"]]
            items += [(LAM * s2, ppm, _h(f, SEED), "coconut", f, smi) for f, smi, s2, ppm in d["coconut"]]
            if rule == "R0" or not items:
                comb = [x[0] for x in items]
            else:
                fs = [frag_score(set_name, mid, x[5], mol_rows) for x in items]
                base = [x[0] for x in items]
                if rule.startswith("LIN_"):
                    b = float(rule.split("_")[1])
                    comb = [s + b * f for s, f in zip(base, fs)]
                else:
                    a = float(rule.split("_")[1])
                    n = len(items)

                    def pct(v):
                        o = sorted(range(n), key=lambda i: -v[i])
                        p = [0.0] * n
                        for r_, i in enumerate(o):
                            p[i] = 1.0 - r_ / (n - 1) if n > 1 else 1.0
                        return p
                    pb, pf = pct(base), pct(fs)
                    comb = [a * x + (1 - a) * y for x, y in zip(pb, pf)]
            order = sorted(range(len(items)), key=lambda i: (-comb[i], items[i][1], items[i][2]))
            ranked = [(items[i][3], items[i][4], items[i][5]) for i in order[:MAX_GUESSES]]
            have = {x[1] for x in ranked}
            for k, smi in d["pad"]:
                if len(ranked) >= MAX_GUESSES:
                    break
                if k not in have:
                    have.add(k)
                    ranked.append(("train", k, smi))
            out[mid] = ranked
        return out

    M = {(n, r): rank_rule(n, sets[n][0], sets[n][2], r) for n in sets for r in RULES}
    res["regression_R0_equals_merge"] = {n: M[(n, "R0")] == merge(sets[n][0], LAM) for n in sets}
    log("R0 == merge: " + json.dumps(res["regression_R0_equals_merge"]))

    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = {}
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    ans_all = {k: v for _, a, _ in sets.values() for k, v in a.items()}
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans_all, pool.map(_comp, list(ans_all.values()))))
        cand = sorted({smi for m in M.values() for lst in m.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for m in M.values() for mid, lst in m.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(okp, "w"))
    log(f"official keys for {len(need):,} same-composition top-25 candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    R = {key: {mid: rank(lst, mid) for mid, lst in m.items()} for key, m in M.items()}

    table = {}
    for n in sets:
        mids = sorted(sets[n][0])
        base = np.array([rr(R[(n, "R0")][m]) for m in mids])
        table[n] = {}
        for r in RULES:
            x = np.array([rr(R[(n, r)][m]) for m in mids])
            d = x - base
            table[n][r] = {"mrr": round(float(x.mean()), 4), "rank1": int(sum(1 for m in mids if R[(n, r)][m] == 1)),
                           "gain_vs_R0": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4) if len(d) > 1 else None,
                           "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        log(f"{n}: " + json.dumps({r: table[n][r]["mrr"] for r in RULES}))
    res["results"] = table
    sel = max(RULES, key=lambda r: (table["T_P050"][r]["mrr"], r == "R0"))
    res["selected_rule"] = sel
    if sel == "R0":
        res["decision"] = {"rule_met": False, "reason": "R0 is best on the tuning set (null result)"}
    else:
        g = lambda n: table[n][sel]
        res["decision"] = {
            "A_P050_gain": g("A_P050")["gain_vs_R0"], "A_P050_se": g("A_P050")["se"],
            "c1_A_P050_gain_gt_2se": g("A_P050")["gain_vs_R0"] > 2 * g("A_P050")["se"],
            "A_P070_gain": g("A_P070")["gain_vs_R0"], "c2_A_P070_gain_ge_0": g("A_P070")["gain_vs_R0"] >= 0,
            "np_class1_cost": -g("np_class1")["gain_vs_R0"], "e180_class1_cost": -g("e180_class1")["gain_vs_R0"],
            "c3_class1_costs_le_0.01": -g("np_class1")["gain_vs_R0"] <= 0.01 and -g("e180_class1")["gain_vs_R0"] <= 0.01}
        res["decision"]["rule_met"] = bool(res["decision"]["c1_A_P050_gain_gt_2se"] and res["decision"]["c2_A_P070_gain_ge_0"]
                                           and res["decision"]["c3_class1_costs_le_0.01"])
    log(f"selected {sel}; decision {json.dumps(res['decision'])}")
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14"] + [f"rank_{r}" for r in RULES])
        for n in sets:
            for m in sorted(sets[n][0]):
                w.writerow([n, m] + [R[(n, r)][m] or "" for r in RULES])
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()

"""exp16b: fragmentation reranking with class-1-guarded selection and fresh evaluation. See config.json (pre-registered,
sha256 fe71e0ce...). Fragment score, rule grid and ordering are exp16's, unchanged.

Run from the project root:  python experiments/exp16b/run.py [--workers 4]
Caches (git-ignored) in data/processed/exp16b/. Writes experiments/exp16b/{sets.json, results.json, per_molecule.csv, run.log}.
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
CACHE = "data/processed/exp16b"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM = 1.5
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
RULES = ["R0"] + [f"RANK_{a}" for a in (0.25, 0.5, 0.75)] + [f"LIN_{b}" for b in (0.5, 1.0, 2.0)]
T_EXCL_SHA_EXP16 = "4274a7eec89768b5febc709380488bd9195944f2948368d8c5ba53de2eded23a"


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

    # ---- pools ------------------------------------------------------------------------------------------------
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    Tset = set(t16["answers"])
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    coco = set(pq.read_table(f"{ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct",
                                                                     "precursor_error_ppm"]).to_pydict()
    rows_lib = {}
    row_key = {}
    for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
        row_key[r] = k
        if (not t) and a in TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
            rows_lib.setdefault(k, {}).setdefault(l, []).append(r)
    del sm
    base = sorted(k for k in rows_lib if k not in used and k not in Tset and nps.get(k, -9) >= 1.0 and 157 <= mass.get(k, 0) <= 1159)

    def class1_set(pool, salt):
        sel = sorted(sorted(pool, key=lambda k: h(f"{SEED}:{salt}:{k}"))[:300])
        rows = {}
        for k in sel:
            lib = sorted(rows_lib[k], key=lambda l: h(f"{SEED}:exp16b_lib:{k}:{l}"))[0]
            for r in sorted(rows_lib[k][lib], key=lambda r: h(f"{SEED}:exp16b_rows:{r}"))[:16]:
                rows[r] = k
        return {"answers": {k: rep[k] for k in sel}, "rows": rows}
    pool1 = [k for k in base if len(rows_lib[k]) >= 2]
    G1 = class1_set(pool1, "exp16b_g1")
    E1 = class1_set([k for k in pool1 if k not in G1["answers"]], "exp16b_e1")
    log(f"G1 {len(G1['answers'])} molecules / {len(G1['rows'])} queries; E1 {len(E1['answers'])} / {len(E1['rows'])}")

    # ---- proximity: T's exclusion set (must reproduce exp16) and E2 selection / masks ---------------------------
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)

    def per_key_sim(k):
        best = np.zeros(len(s_key))
        for i in rows_of.get(k, []):
            a = fp[i]
            inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
        pk = np.zeros(len(keys_u))
        np.maximum.at(pk, code, best)
        pk[np.searchsorted(keys_u, k)] = -1.0
        return pk

    ppath = os.path.join(CACHE, "proximity.pkl")
    prox = pickle.load(open(ppath, "rb")) if os.path.exists(ppath) else {}

    def relatives(k, t):
        if k not in prox:
            pk = per_key_sim(k)
            sel = np.flatnonzero(pk >= 0.45)
            prox[k] = (list(zip(keys_u[sel].tolist(), pk[sel].tolist())), float(np.max(pk)))
        return {kk for kk, v in prox[k][0] if v >= t}
    T_ex = set(Tset)
    for k in sorted(Tset):
        T_ex |= relatives(k, 0.5)
    t_sha = hashlib.sha256("\n".join(sorted(T_ex)).encode()).hexdigest()
    res["T_exclusion_matches_exp16"] = t_sha == T_EXCL_SHA_EXP16
    log(f"T exclusion set {len(T_ex):,} keys; matches exp16: {res['T_exclusion_matches_exp16']}")
    pool2 = sorted((k for k in base if iks.get(k, set()) & coco and k not in G1["answers"] and k not in E1["answers"]
                    and k not in T_ex), key=lambda k: h(f"{SEED}:exp16b_e2:{k}"))
    selE2 = []
    for k in pool2:  # family-disjoint from T: no T answer at Tanimoto >= 0.5 (T_ex already holds every key >= 0.5 to a T answer)
        selE2.append(k)
        if len(selE2) == 300:
            break
    selE2 = sorted(selE2)
    rowsE2 = {r: k for k in selE2 for r in sorted([r for l in rows_lib[k].values() for r in l],
                                                  key=lambda r: h(f"{SEED}:exp16b_e2rows:{r}"))[:16]}
    E2 = {"answers": {k: rep[k] for k in selE2}, "rows": rowsE2}
    E2_ex = {}
    for t in (0.5, 0.7):
        ex = set(selE2)
        for k in selE2:
            ex |= relatives(k, t)
        E2_ex[t] = ex
    pickle.dump(prox, open(ppath, "wb"))
    del fp
    res["sets"] = {"G1": len(G1["answers"]), "E1": len(E1["answers"]), "E2": len(selE2),
                   "pool_class1": len(pool1), "pool_class2_family_disjoint_from_T": len(pool2),
                   "E2_excluded_keys": {str(t): len(v) for t, v in E2_ex.items()},
                   "E2_family_disjoint_from_T": not (set(selE2) & T_ex)}
    json.dump({n: {"answers": sorted(S["answers"]), "query_rows": sorted(S["rows"])} for n, S in (("G1", G1), ("E1", E1), ("E2", E2))},
              open(os.path.join(HERE, "sets.json"), "w"))
    log(f"sets {json.dumps(res['sets'])}")

    # ---- scoring (masked references) ------------------------------------------------------------------------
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
    sets, leak = {}, {}
    sets["T_P050"] = (pickle.load(open("data/processed/exp16/scored_T_P050.pkl", "rb")), {k: rep[k] for k in Tset},
                      {r: row_key[r] for r in t16["query_rows"]})
    for name, S in (("G1", G1), ("E1", E1)):
        exr = pa.array(sorted(S["rows"]), pa.int64())
        sha = hashlib.sha256(("rows:" + ",".join(map(str, sorted(S["rows"])))).encode()).hexdigest()
        mask = lambda row_id, keys, exr=exr: ~pc.is_in(pa.array(row_id), value_set=exr).to_numpy(zero_copy_only=False)
        sc = scored(name, S["rows"], mask, sha)
        sets[name] = (sc, S["answers"], S["rows"])
        leak[name] = {"answer_among_training_candidates": round(float(np.mean([any(c[0] == m for c in sc[m]["train"]) for m in sc])), 3)}
    for t, v in ((0.5, "P050"), (0.7, "P070")):
        ex = E2_ex[t]
        sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
        exa = pa.array(sorted(ex), pa.string())
        mask = lambda row_id, keys, exa=exa: ~pc.is_in(keys, value_set=exa).to_numpy(zero_copy_only=False)
        sc = scored(f"E2_{v}", E2["rows"], mask, sha)
        sets[f"E2_{v}"] = (sc, E2["answers"], E2["rows"])
        near = []
        for k in selE2:
            rem = [val for kk, val in prox[k][0] if kk not in ex]
            near.append(max(rem) if rem else None)
        vals = [x for x in near if x is not None]
        leak[f"E2_{v}"] = {"excluded_keys": len(ex), "exclusion_sha256": sha,
                           "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                           "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex),
                           "nearest_relative_max_listed": max(vals) if vals else None,
                           "answers_without_listed_relative_>=0.45": sum(x is None for x in near)}
    rowsA = dict(zip(load_query_set("np_class1", "v5").queries["row_id"].to_pylist(), load_query_set("np_class1", "v5").queries["scoring_ik14"].to_pylist()))
    ansA = load_query_set("np_class1", "v5").answers
    for v in ("P050", "P070"):
        sets[f"A_{v}"] = (pickle.load(open(f"data/processed/exp15/scored_A_np_{v}.pkl", "rb")), ansA, rowsA)
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        sets[g] = (pickle.load(open(p, "rb")), q.answers, dict(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist())))
    res["leakage"] = leak
    log("sets scored: " + json.dumps({n: len(v[0]) for n, v in sets.items()}) + " leakage " + json.dumps(leak))

    # ---- query spectra and fragments (exp16 code) --------------------------------------------------------------
    allrows = {}
    for n, (_, _, rows) in sets.items():
        allrows.update(rows)
    qt = query_table(np.array(sorted(allrows), dtype=np.int64), allrows)
    cfg = Config()
    spec = {}
    for rid, mzs, its, pmz, md in zip(qt["row_id"].to_pylist(), qt["ms2_mzs"].to_pylist(), qt["ms2_normalized_intensities"].to_pylist(),
                                       qt["precursor_mz"].to_pylist(), qt["ionization_mode"].to_pylist()):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity, max_peaks=cfg.max_peaks,
                                precursor_margin=cfg.precursor_margin)
        spec[rid] = (np.asarray(mz, float), np.asarray(it, float), md)
    del qt
    fpath = os.path.join(CACHE, "fragments.pkl")
    frags = pickle.load(open("data/processed/exp16/fragments.pkl", "rb"))
    if os.path.exists(fpath):
        frags.update(pickle.load(open(fpath, "rb")))
    need = sorted({c[1] for sc, _, _ in sets.values() for d in sc.values() for c in d["train"] + d["coconut"]} - set(frags))
    log(f"fragmenting {len(need):,} new candidate structures")
    new = {}
    with Pool(args.workers) as pool:
        for i in range(0, len(need), 20000):
            new.update(pool.map(_frag, need[i:i + 20000], chunksize=64))
    frags.update(new)
    pickle.dump(new, open(fpath, "wb"))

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
                base_s = [x[0] for x in items]
                if rule.startswith("LIN_"):
                    b = float(rule.split("_")[1])
                    comb = [s + b * f for s, f in zip(base_s, fs)]
                else:
                    a = float(rule.split("_")[1])
                    n = len(items)

                    def pct(v):
                        o = sorted(range(n), key=lambda i: -v[i])
                        p = [0.0] * n
                        for r_, i in enumerate(o):
                            p[i] = 1.0 - r_ / (n - 1) if n > 1 else 1.0
                        return p
                    pb, pf = pct(base_s), pct(fs)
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
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json",
              "data/processed/exp16/official_keys.json", okp):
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
        base_rr = np.array([rr(R[(n, "R0")][m]) for m in mids])
        table[n] = {}
        for r in RULES:
            x = np.array([rr(R[(n, r)][m]) for m in mids])
            d = x - base_rr
            table[n][r] = {"mrr": round(float(x.mean()), 4), "rank1": int(sum(1 for m in mids if R[(n, r)][m] == 1)),
                           "gain_vs_R0": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4),
                           "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        log(f"{n}: " + json.dumps({r: table[n][r]["mrr"] for r in RULES}))
    res["results"] = table

    # ---- pre-registered selection and decision ------------------------------------------------------------------
    qualifying = [r for r in RULES if table["G1"][r]["gain_vs_R0"] >= -0.01]
    sel = max(qualifying, key=lambda r: (table["T_P050"][r]["mrr"], r == "R0", -RULES.index(r)))
    res["qualifying_rules_G1"] = qualifying
    res["selected_rule"] = sel
    if sel == "R0":
        res["decision"] = {"rule_met": False, "reason": "R0 selected (null result)"}
    else:
        g = lambda n: table[n][sel]
        dec = {"E2_P050_gain": g("E2_P050")["gain_vs_R0"], "E2_P050_se": g("E2_P050")["se"],
               "c1_E2_P050_gain_gt_2se": g("E2_P050")["gain_vs_R0"] > 2 * g("E2_P050")["se"],
               "E2_P070_gain": g("E2_P070")["gain_vs_R0"], "c2_E2_P070_gain_ge_0": g("E2_P070")["gain_vs_R0"] >= 0,
               "E1_loss": -g("E1")["gain_vs_R0"], "np_class1_loss": -g("np_class1")["gain_vs_R0"],
               "e180_class1_loss": -g("e180_class1")["gain_vs_R0"]}
        dec["c3_class1_losses_le_0.01"] = all(dec[k] <= 0.01 for k in ("E1_loss", "np_class1_loss", "e180_class1_loss"))
        dec["rule_met"] = bool(dec["c1_E2_P050_gain_gt_2se"] and dec["c2_E2_P070_gain_ge_0"] and dec["c3_class1_losses_le_0.01"])
        res["decision"] = dec
    log(f"qualifying {qualifying}; selected {sel}; decision {json.dumps(res['decision'])}")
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

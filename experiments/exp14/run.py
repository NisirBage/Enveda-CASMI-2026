"""exp14: transfer-gap diagnostic. See config.json (pre-registered). Analysis only; no submissions.

Run from the project root:  python experiments/exp14/run.py [--workers 6]
Writes experiments/exp14/{results.json, per_molecule.csv, run.log}. Cache: data/processed/exp14/.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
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
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
CACHE = "data/processed/exp14"
LAM = 1.5
LB = CFG["observed_public_lb"]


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
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.generated import GeneratedAsset, generated_candidates, score_generated
    from casmi.pipeline2 import _POP, _fp_matrix, Config, load_external, merge, score_candidates, score_external
    from casmi.splits import load_query_set

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config": CFG}

    # ---- sets (identical construction to exp12/exp13) ---------------------------------------------------
    SRC = {"np_class1": "data/processed/exp12/scored_np_class1.pkl", "e180_class1": "data/processed/exp12/scored_e180_class1.pkl",
           "np_class2": "data/processed/exp11/scored_np_class2.pkl", "rare_np_class2": "data/processed/exp11/scored_rare_np_class2.pkl",
           "pc_gap": "data/processed/exp11/scored_pc_gap.pkl"}
    scored, answers, qsets = {}, {}, {}
    for n, p in SRC.items():
        scored[n] = pickle.load(open(p, "rb"))
        qsets[n] = load_query_set(n, "v5")
        answers[n] = qsets[n].answers
    pops = {}
    for r in csv.DictReader(open("experiments/exp11/per_molecule.csv", encoding="utf-8")):
        pops.setdefault(r["population"], set()).add(r["scoring_ik14"])
    for name, pop in (("C3", "C3"), ("C2p", "C2p")):
        scored[name] = {k: v for k, v in scored["pc_gap"].items() if k in pops[pop]}
        answers[name] = {k: v for k, v in answers["pc_gap"].items() if k in pops[pop]}
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = {}
    for p in ("data/processed/exp10/official_keys.json", "data/processed/exp11/official_keys.json", "data/processed/exp12/official_keys.json",
              os.path.join(CACHE, "official_keys.json")):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    sc3 = {}
    for mid, d in scored["np_class2"].items():
        d3 = copy.copy(d)
        bad = {f for f, s, *_ in d["coconut"] if f in iks.get(mid, ()) or key_cache.get(s, okeys.get(s)) == mid}
        d3["coconut"] = [c for c in d["coconut"] if c[0] not in bad]
        d3["exclude_fast"] = d["exclude_fast"] - bad
        sc3[mid] = d3
    scored["np_class3"], answers["np_class3"] = sc3, dict(answers["np_class2"])
    SETS = ["np_class1", "e180_class1", "np_class2", "rare_np_class2", "pc_gap", "C2p", "C3", "np_class3"]
    log("sets ready: " + json.dumps({n: len(scored[n]) for n in SETS}))

    # ---- part A: label-free features (+ local test.parquet as format reference) --------------------------
    tpath = os.path.join(CACHE, "scored_local_test.pkl")
    test = pq.read_table("data/raw/test.parquet")
    if not os.path.exists(tpath):
        sc = score_candidates(test, "data/raw/train.parquet", "data/processed/submission_bundle_v2", Config(),
                              log=lambda s: print(f"    local_test {s}", flush=True))
        pickle.dump(sc, open(tpath, "wb"))
    scored_test = pickle.load(open(tpath, "rb"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "adduct", "is_timstof"]).to_pydict()
    row_add = dict(zip(sm["row_id"], sm["adduct"]))
    row_tims = dict(zip(sm["row_id"], sm["is_timstof"]))
    del sm
    feat = {}

    def describe(sc, adducts, tims, nspec):
        top1 = [float(d["nb"][1][0]) if len(d["nb"][1]) else 0.0 for d in sc.values()]
        top10 = [float(np.mean(d["nb"][1])) if len(d["nb"][1]) else 0.0 for d in sc.values()]
        masses = [d["mass"] for d in sc.values() if math.isfinite(d["mass"])]
        tot = sum(adducts.values())
        return {"molecules": len(sc), "timstof_share": round(tims, 3), "spectra_per_molecule_median": float(np.median(nspec)),
                "adduct_share": {a: round(c / tot, 3) for a, c in sorted(adducts.items(), key=lambda x: -x[1])[:5]},
                "mass_median": round(float(np.median(masses)), 1),
                "top1_spectral_quartiles": [round(float(q), 3) for q in np.percentile(top1, [25, 50, 75])],
                "top10_mean_spectral_median": round(float(np.median(top10)), 3)}
    for n in ["np_class1", "e180_class1", "np_class2", "rare_np_class2", "pc_gap", "C3"]:
        base = "pc_gap" if n == "C3" else n
        q = qsets[base].queries.to_pydict()
        keep = set(scored[n])
        rows = [r for r, k in zip(q["row_id"], q["scoring_ik14"]) if k in keep]
        ad = {}
        for r in rows:
            ad[row_add[r]] = ad.get(row_add[r], 0) + 1
        ns = {}
        for k in q["scoring_ik14"]:
            if k in keep:
                ns[k] = ns.get(k, 0) + 1
        feat[n] = describe(scored[n], ad, float(np.mean([bool(row_tims[r]) for r in rows])), list(ns.values()))
    ad = {}
    for a in test["adduct"].to_pylist():
        ad[a] = ad.get(a, 0) + 1
    ns = {}
    for m in test["molecule_id"].to_pylist():
        ns[m] = ns.get(m, 0) + 1
    feat["local_test (enveda-180 placeholder, format only)"] = describe(scored_test, ad, 1.0, list(ns.values()))
    res["part_A_label_free"] = feat
    log("part A done")

    # ---- part B: family density of the answer in the (masked) reference -----------------------------------
    smap = pq.read_table("data/processed/submission_bundle_v2/structure_map.parquet", columns=["normalized_smiles", "scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    s_smi = smap["normalized_smiles"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    first = {}
    for i, k in enumerate(s_key):
        first.setdefault(k, i)
    key_arr = np.array(s_key, dtype=object)
    smi_idx = {s: i for i, s in enumerate(s_smi)}
    dens = {}
    for n in ["np_class1", "e180_class1", "np_class2", "rare_np_class2", "pc_gap", "C3"]:
        base = "pc_gap" if n == "C3" else n
        excl = qsets[base].excluded_molecules
        excl_mask = np.array([k in excl for k in s_key]) if excl else np.zeros(len(s_key), bool)
        out = []
        for mid, smi in answers[n].items():
            i = smi_idx.get(smi, first.get(mid))
            a = fp[i]
            inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            t = inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1)
            ok = (key_arr != mid) & ~excl_mask
            tk = t[ok]
            ks = key_arr[ok]
            out.append((len(set(ks[tk >= 0.7])), len(set(ks[tk >= 0.5])), float(tk.max()) if tk.size else 0.0))
        o = np.array(out)
        dens[n] = {"n": len(out), "relatives_T07_median": float(np.median(o[:, 0])), "share_with_any_T07": round(float(np.mean(o[:, 0] > 0)), 3),
                   "relatives_T05_median": float(np.median(o[:, 1])), "max_tanimoto_median": round(float(np.median(o[:, 2])), 3)}
        log(f"density {n}: {dens[n]}")
    res["part_B_family_density"] = dens
    del fp

    # ---- part C: per-system per-set reciprocal ranks ---------------------------------------------------------
    st3 = json.load(open("data/processed/submission_bundle_v3/sub003_settings.json"))
    ext_pc = load_external("data/processed/submission_bundle_v3/pubchem.parquet")
    pubchem = {n: score_external(scored[n], **ext_pc) for n in SETS}
    del ext_pc
    log("PubChem candidates scored")
    G = GeneratedAsset("data/processed/generated_v1")
    gen = {n: score_generated(scored[n], generated_candidates(scored[n], G), G) for n in SETS}
    del G
    log("generated candidates scored")

    def merged(n, system):
        sc = scored[n]
        if system == "sub001":  # class-1 only: training candidates (no COCONUT), as sub001's train-only pool
            return merge({k: dict(v, coconut=[]) for k, v in sc.items()}, LAM)
        if system == "sub002":
            return merge(sc, LAM)
        if system == "sub003":
            return merge(sc, LAM, external=pubchem[n], ext_mu=st3["pubchem_mu"], ext_tau=st3["pubchem_tau"])
        if system == "sub004":
            return merge(sc, LAM, external=gen[n], ext_mu=1.0, ext_tau=-math.inf)
    SYS = ["sub001", "sub002", "sub003", "sub004"]
    M = {(n, s): merged(n, s) for n in SETS for s in SYS}
    ans_all = {k: v for n in SETS for k, v in answers[n].items()}
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans_all, pool.map(_comp, list(ans_all.values()))))
        cand = sorted({smi for (n, s), m in M.items() for mid, lst in m.items() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for (n, s), m in M.items() for mid, lst in m.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        log(f"official keys for {len(need):,} same-composition top-25 candidates")
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump({k: v for k, v in okeys.items()}, open(os.path.join(CACHE, "official_keys.json"), "w"))

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    RR = {(n, s): {mid: rr(rank(M[(n, s)][mid], mid)) for mid in sorted(scored[n])} for n in SETS for s in SYS}
    mrr = {n: {s: float(np.mean(list(RR[(n, s)].values()))) for s in SYS} for n in SETS}
    res["mrr_by_set_and_system"] = mrr
    checks = {"sub002_np_class1": mrr["np_class1"]["sub002"], "exp05": 0.8300503531556164,
              "sub004_np_class3": mrr["np_class3"]["sub004"], "exp12": 0.11311111111111112,
              "sub003_rare": mrr["rare_np_class2"]["sub003"], "exp10": 0.37979498245999527}
    res["consistency_checks"] = checks
    log("MRR " + json.dumps({n: {s: round(v, 4) for s, v in d.items()} for n, d in mrr.items()}))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14"] + [f"rr_{s}" for s in SYS])
        for n in SETS:
            for mid in sorted(scored[n]):
                w.writerow([n, mid] + [round(RR[(n, s)][mid], 6) for s in SYS])

    # ---- part C: mixture fit on the leaderboard ---------------------------------------------------------------
    proxies = CFG["part_C_mixture"]["classes"]
    pmap = {"pc_gap_in_pubchem (exp11 C2p)": "C2p", "np_class3_with_pubchem": "np_class3"}
    lb = np.array([LB[s] for s in SYS])
    step = 0.01
    grid = np.arange(0, 1 + 1e-9, step)
    combos = np.array([c for c in itertools.product(range(len(grid)), repeat=3)], dtype=np.int16)
    fits = []
    for p1, p2c, p2p, p3 in itertools.product(proxies["class1"], proxies["class2_coconut"], proxies["class2_pubchem_only"], proxies["class3"]):
        sets4 = [p1, p2c, pmap.get(p2p, p2p), p3]
        A = np.array([[mrr[s4][s] for s4 in sets4] for s in SYS])  # systems x classes
        # paired noise of LB deltas vs sub002 for a public split of n molecules (class shares weight the variances)
        var = {s: [float(np.var([RR[(s4, s)][k] - RR[(s4, "sub002")][k] for k in scored[s4]], ddof=1)) for s4 in sets4] for s in SYS}
        best = None
        feasible = []
        for c3i in range(len(grid)):
            c3 = grid[c3i]
            # enumerate c1, c2c, c2p on the grid with c1 + c2c + c2p + c3 <= 1
            sub = combos[(combos.sum(axis=1) * step + c3) <= 1 + 1e-9]
            C = np.column_stack([grid[sub[:, 0]], grid[sub[:, 1]], grid[sub[:, 2]], np.full(len(sub), c3)])
            pred = C @ A.T                                     # combos x systems
            d_pred = pred - pred[:, [1]]
            d_obs = lb - lb[1]
            # Var(LB delta) = sum_k c_k^2 var_k / n_k with n_k = c_k * n  ->  (C @ var) / n, public n = 150
            sd = np.sqrt(np.column_stack([(C @ np.array(var[s])) / 150.0 for s in SYS]))
            sd[:, 1] = 0.0
            sd_abs = 0.03
            z = np.column_stack([(d_pred[:, j] - d_obs[j]) / np.maximum(sd[:, j], 1e-4) for j in (0, 2, 3)]
                                + [(pred[:, 1] - lb[1]) / sd_abs])
            chi = (z ** 2).sum(axis=1)
            ok = np.all(np.abs(z) <= 2, axis=1)
            if ok.any():
                feasible.append(C[ok])
            j = int(np.argmin(chi))
            if best is None or chi[j] < best[0]:
                best = (float(chi[j]), C[j].tolist(), pred[j].tolist(), z[j].tolist())
        F = np.vstack(feasible) if feasible else np.zeros((0, 4))
        fits.append({"proxies": {"class1": p1, "class2_coconut": p2c, "class2_pubchem_only": p2p, "class3": p3},
                     "proxy_mrr_by_system": {s: dict(zip(["class1", "class2_coconut", "class2_pubchem_only", "class3"], A[i].round(4).tolist()))
                                             for i, s in enumerate(SYS)},
                     "best_fit": {"chi2": round(best[0], 3), "shares": [round(x, 2) for x in best[1]],
                                  "pred_lb": [round(x, 4) for x in best[2]], "z": [round(x, 2) for x in best[3]]},
                     "feasible_share_vectors_all_abs_z_le_2": int(len(F)),
                     "feasible_share_ranges": ({k: [round(float(F[:, i].min()), 2), round(float(F[:, i].max()), 2)]
                                                for i, k in enumerate(["class1", "class2_coconut", "class2_pubchem_only", "class3"])} if len(F) else None)})
        log(f"fit {sets4}: chi2={best[0]:.2f} shares={np.round(best[1], 2).tolist()} feasible={len(F)}")
    res["part_C_fits"] = fits

    # transfer factors: scale the gain of each new component until the LB delta matches (point estimate at mid shares)
    tf = {}
    d_obs3, d_obs4 = LB["sub003"] - LB["sub002"], LB["sub004"] - LB["sub002"]
    for p3 in ("np_class3", "C3"):
        for c1, c2c, cu in ((0.16, 0.24, 0.60), (0.20, 0.28, 0.52), (0.24, 0.33, 0.43)):
            cost4 = c1 * (mrr["np_class1"]["sub004"] - mrr["np_class1"]["sub002"]) + c2c * (mrr["np_class2"]["sub004"] - mrr["np_class2"]["sub002"])
            gain4 = cu * (mrr[p3]["sub004"] - mrr[p3]["sub002"])
            tf[f"{p3} c1={c1} c2c={c2c} unreached={cu}"] = {"predicted_delta_sub004": round(cost4 + gain4, 4), "observed": round(d_obs4, 4),
                                                             "transfer_factor_needed": round((d_obs4 - cost4) / gain4, 3) if gain4 else None}
    for p2p in ("C2p", "np_class3"):
        for c1, c2c, cu in ((0.16, 0.24, 0.60), (0.20, 0.28, 0.52), (0.24, 0.33, 0.43)):
            cost3 = c1 * (mrr["np_class1"]["sub003"] - mrr["np_class1"]["sub002"]) + c2c * (mrr["np_class2"]["sub003"] - mrr["np_class2"]["sub002"])
            gain3 = cu * (mrr[p2p]["sub003"] - mrr[p2p]["sub002"])
            tf[f"sub003 {p2p} c1={c1} c2c={c2c} unreached={cu}"] = {"predicted_delta_sub003": round(cost3 + gain3, 4), "observed": round(d_obs3, 4),
                                                                     "transfer_factor_needed": round((d_obs3 - cost3) / gain3, 3) if gain3 else None}
    res["transfer_factors"] = tf
    # paired noise of the observed deltas (public n unknown)
    noise = {}
    for s in ("sub003", "sub004"):
        for npub in (100, 150, 200):
            for c1, c2c, cu, p in ((0.2, 0.28, 0.52, "np_class3"),):
                v = (c1 * np.var([RR[("np_class1", s)][k] - RR[("np_class1", "sub002")][k] for k in scored["np_class1"]], ddof=1)
                     + c2c * np.var([RR[("np_class2", s)][k] - RR[("np_class2", "sub002")][k] for k in scored["np_class2"]], ddof=1)
                     + cu * np.var([RR[(p, s)][k] - RR[(p, "sub002")][k] for k in scored[p]], ddof=1))
                noise[f"{s} n_public={npub}"] = round(float(math.sqrt(v / npub)), 4)
    res["paired_noise_sd_of_delta"] = noise
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()
